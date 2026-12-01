"""Direction-independent calibration with Jones matrices.

An antenna `p` measures the voltages `J_p s` of the incoming signal `s`, one
entry per feed. The matrix `J_p` is the Jones matrix of the antenna and holds
every effect between the sky and the correlator that is the same for all
directions: electronic gain, bandpass, delay, leakage. The correlator output
of the baseline `(p, q)` is

    V_pq = J_p B_pq J_q^H,

where `B_pq` is the coherency matrix of the uncorrupted model visibilities,
`[[RR, RL], [LR, LL]]` or `[[XX, XY], [YX, YY]]`. `J_p` is a product of
effects, for example `J_p = D_p G_p B_p` (leakage, gain, bandpass), each a
`JonesMatrix`. `DICalibration` multiplies them and applies the result to the
sky coherency.

The Jones matrices live on `JonesAxes`, which several observations can share:
a target and its calibrators see the same gain, each at its own antennas and
times. One `DICalibration` per observation reads the shared matrices.
"""

from collections.abc import Sequence
from functools import reduce
from operator import add

import jax.numpy as jnp
import nifty.re as jft
import numpy as np
from jax import Array
from numpy.typing import ArrayLike

from ..data.observation import Observation
from .jones import JonesAxes, coherency_products, join_models, jones_axes

# A 2x2 matrix as its non-zero elements, `{(a, b): J_ab}`, see `_elements`
Elements = dict[tuple[int, int], Array]


def _elements(jones: Array, n_feed: int) -> Elements:
    """`{(a, b): J_ab}` of one effect `(n_pol, ...)`, zero elements left out."""
    if len(jones) == n_feed**2 > 1:
        return {
            (a, b): jones[n_feed * a + b] for a in range(n_feed) for b in range(n_feed)
        }
    return {(a, a): jones[a % len(jones)] for a in range(n_feed)}


def _index(axis: np.ndarray, values: np.ndarray, name: str) -> np.ndarray:
    """Where `values` sit on the sorted `axis`."""
    index = np.minimum(np.searchsorted(axis, values), len(axis) - 1)
    if np.any(axis[index] != values):
        raise ValueError(f"{name} of the data are not on the axes of the Jones matrices")
    return index


def _matmul(m: Elements, n: Elements) -> Elements:
    out = {}
    for (a, c), u in m.items():
        for (c_, b), v in n.items():
            if c == c_:
                out[a, b] = out[a, b] + u * v if (a, b) in out else u * v
    return out


class DICalibration(jft.Model):
    """The sky coherency as the antennas measure it, `J_p B_pq J_q^H`.

    The Jones matrix of antenna `p` is the product of `jones_matrices` in the
    order of the list, at the time and the frequencies of the visibility. The
    last entry acts first on the signal, the first entry sits next to the
    correlator. `p` is `ant1` of the row, `q` is `ant2`. If no entry is full,
    the visibility `ab` reduces to `g_pa * B_ab * conj(g_qb)`.

    Parameters
    ----------
    observation: Observation
        Provides the antennas, times, frequencies and polarizations of the
        data. Baselines must share their time stamps: the time axis has one
        entry per distinct time.
    jones_matrices: Sequence[jft.Model]
        The effects in the order of the matrix product. Each has the target
        of a `JonesMatrix`.
    sky_coherency: jft.Model | ArrayLike
        The uncorrupted model visibilities in the products of
        `coherency_products(observation, full_coherency)`: the data's products,
        or with `full_coherency` all products of the feed basis, which a full
        Jones matrix on data without cross hands needs. A model for
        self-calibration, with named latents (`sky_key` of
        `interferometry_response`). A fixed array for a calibration step.
        The output has the data's products either way.
    axes: JonesAxes | None
        The axes of `jones_matrices`. None for those of `observation` alone.
        Jones matrices that several observations share live on
        `jones_axes([observation, ...])`; each row of the data reads them at
        its antennas, time and frequencies.

    Raises
    ------
    ValueError
        If the data are not on the axes, a Jones matrix does not fit the
        axes, the sky coherency does not fit the observation,
        a full Jones matrix meets a sky coherency without all four products,
        or two models name the same latent with different shapes.

    Examples
    --------
    >>> vis = DICalibration(obs, [leakage, gain, bandpass], response)  # J = D G B
    >>> lh = build_likelihood(obs, vis)

    Leakage on data with the parallel hands only, RR and LL; the response also
    predicts RL and LR:

    >>> response = interferometry_response(obs, grid, backend, full_coherency=True)
    >>> vis = DICalibration(obs, [leakage, gain], response)

    One gain for a target and its calibrator:

    >>> axes = jones_axes([target, calibrator])
    >>> jones = build_jones_matrices(config, axes)
    >>> vis_target = DICalibration(target, jones, response, axes)
    >>> vis_calibrator = DICalibration(calibrator, jones, point_source, axes)
    """

    def __init__(
        self,
        observation: Observation,
        jones_matrices: Sequence[jft.Model],
        sky_coherency: jft.Model | ArrayLike,
        axes: JonesAxes | None = None,
    ):
        axes = jones_axes(observation) if axes is None else axes
        n_feed = len(axes.feeds)
        labels = observation.polarization_labels
        if not set("".join(labels)) <= set(axes.feeds):
            raise ValueError(f"the data {labels} have feeds that are not in {axes.feeds}")
        positions = observation.antenna_positions
        self._ant1 = _index(axes.antennas, positions.ant1, "antennas")
        self._ant2 = _index(axes.antennas, positions.ant2, "antennas")
        self._time = _index(axes.times, positions.time, "times")
        freq = _index(axes.frequencies, observation.freq, "frequencies")
        # None: the frequency axis of the Jones matrices is that of the data
        own = np.array_equal(freq, np.arange(len(axes.frequencies)))
        self._freq = None if own else freq
        if not isinstance(sky_coherency, jft.Model):  # a model without latents
            fixed = sky_coherency
            sky_coherency = jft.Model(lambda x: fixed, domain={}, init=lambda key: {})
        jones_matrices = list(jones_matrices)
        if not jones_matrices:
            raise ValueError("needs Jones matrices")
        domain, init = join_models([*jones_matrices, sky_coherency])
        for position, jones in enumerate(jones_matrices):
            name = getattr(jones, "name", None) or position
            n_pol, *shape = jones.target.shape
            # shortcut: one feed in the bookkeeping, needs the feed basis (R, L) for one hand
            if n_pol == 4 and n_feed == 1:
                raise ValueError(
                    f"Jones matrix {name} is full, but the data {labels} hold one "
                    f"feed {axes.feeds}: full Jones matrices on single-hand or "
                    "Stokes I data are not supported yet, use a scalar one"
                )
            if n_pol not in (1, n_feed, n_feed**2) or any(
                s not in (1, f) for s, f in zip(shape, axes.shape[1:], strict=True)
            ):
                raise ValueError(
                    f"Jones matrix {name} {jones.target.shape}, feeds {axes.feeds}, "
                    f"(n_antenna, n_time, n_frequency) {axes.shape[1:]}"
                )
        # the data's products, or all of the feed basis, see `coherency_products`
        shape = tuple(sky_coherency.target.shape)
        for full_coherency in (False, True):
            sky_labels = coherency_products(observation, full_coherency)
            if shape == (len(sky_labels),) + observation.vis.shape[1:]:
                break
        else:
            raise ValueError(
                f"sky coherency {shape}, data {observation.vis.shape}, "
                f"full coherency {coherency_products(observation, True)}"
            )
        # the visibility `k` is the product of the feeds `a` of ant1, `b` of ant2
        feed = axes.feeds.index
        self._products = [(feed(label[0]), feed(label[-1])) for label in labels]
        self._sky_row = {(feed(l[0]), feed(l[-1])): k for k, l in enumerate(sky_labels)}
        full = any(m.target.shape[0] == n_feed**2 > 1 for m in jones_matrices)
        if full and len(sky_labels) != n_feed**2:
            raise ValueError(
                f"a full Jones matrix mixes the feeds {axes.feeds}: the sky coherency "
                f"needs all their products, not {sky_labels}; build the response "
                "with `full_coherency=True`"
            )

        self._n_feed, self._cube = n_feed, axes.shape[1:3]
        self.jones_matrices = jones_matrices
        self.sky_coherency = sky_coherency

        super().__init__(domain=domain, init=init)

    def __call__(self, x: dict[str, Array]) -> Array:
        # A matrix is the dict `{(a, b): J_ab}` of its non-zero elements, so XLA
        # sees elementwise products only. An einsum over 2x2 is 20 times slower.
        effects = (_elements(j(x), self._n_feed) for j in self.jones_matrices)
        jones = reduce(_matmul, effects)

        # (n_antenna|1, n_time|1, n_freq|1) -> (n_row, n_freq|1)
        def rows(element: Array, ant: np.ndarray) -> Array:
            if self._freq is not None and element.shape[2] > 1:
                element = element[:, :, self._freq]
            element = jnp.broadcast_to(element, self._cube + element.shape[2:])
            return element[ant, self._time]

        jones1 = {k: rows(v, self._ant1) for k, v in jones.items()}
        jones2 = {k: rows(v, self._ant2).conj() for k, v in jones.items()}
        sky = self.sky_coherency(x)

        # sum over c, d of J_p[a, c] B[c, d] conj(J_q[b, d])
        def measured(a: int, b: int) -> Array:
            terms = (
                u * sky[self._sky_row[c, d]] * v
                for (a_, c), u in jones1.items() if a_ == a
                for (b_, d), v in jones2.items() if b_ == b
            )  # fmt: skip
            return reduce(add, terms)

        return jnp.stack([measured(a, b) for a, b in self._products])
