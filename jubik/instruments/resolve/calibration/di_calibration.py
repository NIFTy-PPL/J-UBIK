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

A Jones matrix carries the axes it lives on, which several observations can
share: a target and its calibrators see the same gain, each at its own
antennas and times. One `DICalibration` per observation reads the matrices.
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
from .jones import coherency_products, join_models, jones_axes

# A 2x2 matrix as its non-zero elements, `{(a, b): J_ab}`, see `_elements`
Elements = dict[tuple[int, int], Array]


def _elements(jones: Array, n_feed: int) -> Elements:
    """`{(a, b): J_ab}` of one effect `(n_pol, ...)`, zero elements left out."""
    if len(jones) == n_feed**2 > 1:
        return {
            (a, b): jones[n_feed * a + b] for a in range(n_feed) for b in range(n_feed)
        }
    return {(a, a): jones[a % len(jones)] for a in range(n_feed)}


def _index(
    axis: np.ndarray, values: np.ndarray, where: str
) -> np.ndarray | None:
    """Where `values` sit on the sorted `axis`; None if they are the axis."""
    index = np.minimum(np.searchsorted(axis, values), len(axis) - 1)
    if np.any(axis[index] != values):
        raise ValueError(f"{where} of the data are not on its axes")
    return None if np.array_equal(index, np.arange(len(axis))) else index


def _to_data(jones: Array, index: tuple[np.ndarray | None, ...]) -> Array:
    """A Jones matrix on its own axes, read on the axes of the data."""
    for axis, i in enumerate(index):
        if i is not None and jones.shape[axis] > 1:
            jones = jnp.take(jones, i, axis=axis)
    return jones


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
        of a `JonesMatrix` and is read at the antennas, times and
        frequencies of the data on its `axes`. A model without `axes` lives
        on `jones_axes(observation)`.
    sky_coherency: jft.Model | ArrayLike
        The uncorrupted model visibilities in the products of
        `coherency_products(observation, full_coherency)`: the data's products,
        or with `full_coherency` all products of the feed basis, which a full
        Jones matrix on data without cross hands needs. A model for
        self-calibration, with named latents (`sky_key` of
        `interferometry_response`). A fixed array for a calibration step.
        The output has the data's products either way.

    Raises
    ------
    ValueError
        If the data are not on the axes of a Jones matrix, a Jones matrix
        does not fit its axes, the sky coherency does not fit the observation,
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

    One gain for a target and its calibrator, on their joint axes:

    >>> jones = build_jones_matrices(config, jones_axes([target, calibrator]))
    >>> vis_target = DICalibration(target, jones, response)
    >>> vis_calibrator = DICalibration(calibrator, jones, point_source)
    """

    def __init__(
        self,
        observation: Observation,
        jones_matrices: Sequence[jft.Model],
        sky_coherency: jft.Model | ArrayLike,
    ):
        axes = jones_axes(observation)  # of the data
        n_feed = len(axes.feeds)
        labels = observation.polarization_labels
        if not isinstance(sky_coherency, jft.Model):  # a model without latents
            fixed = sky_coherency
            sky_coherency = jft.Model(lambda x: fixed, domain={}, init=lambda key: {})
        jones_matrices = list(jones_matrices)
        if not jones_matrices:
            raise ValueError("needs Jones matrices")
        domain, init = join_models([*jones_matrices, sky_coherency])
        self._to_data = []
        for position, jones in enumerate(jones_matrices):
            name = getattr(jones, "name", None) or position
            n_pol = jones.target.shape[0]
            own = getattr(jones, "axes", None) or axes
            # shortcut: one feed in the bookkeeping, needs the feed basis (R, L) for one hand
            if n_pol == 4 and n_feed == 1:
                raise ValueError(
                    f"Jones matrix {name} is full, but the data {labels} hold one "
                    f"feed {axes.feeds}: full Jones matrices on single-hand or "
                    "Stokes I data are not supported yet, use a scalar one"
                )
            if not own.fits(jones.target.shape):
                raise ValueError(
                    f"Jones matrix {name} {jones.target.shape}, feeds {own.feeds}, "
                    f"(n_antenna, n_time, n_frequency) {own.shape[1:]}"
                )
            feeds = None
            if own.feeds != axes.feeds:
                # a diagonal matrix gives the feeds of the data, a full one mixes them
                if not set(axes.feeds) <= set(own.feeds) or n_pol == len(own.feeds) ** 2:
                    raise ValueError(
                        f"Jones matrix {name} has the feeds {own.feeds}, "
                        f"the data {labels} the feeds {axes.feeds}"
                    )
                feeds = np.array([own.feeds.index(f) for f in axes.feeds])
            where = f"Jones matrix {name}: the %s"
            self._to_data.append((
                feeds,
                _index(own.antennas, axes.antennas, where % "antennas"),
                _index(own.times, axes.times, where % "times"),
                # in the order of the channels of the data
                _index(own.frequencies, observation.freq, where % "frequencies"),
            ))  # fmt: skip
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

        positions = observation.antenna_positions
        self._ant1 = np.searchsorted(axes.antennas, positions.ant1)
        self._ant2 = np.searchsorted(axes.antennas, positions.ant2)
        self._time = np.searchsorted(axes.times, positions.time)
        self._n_feed, self._cube = n_feed, axes.shape[1:3]
        self.jones_matrices = jones_matrices
        self.sky_coherency = sky_coherency

        super().__init__(domain=domain, init=init)

    def __call__(self, x: dict[str, Array]) -> Array:
        # A matrix is the dict `{(a, b): J_ab}` of its non-zero elements, so XLA
        # sees elementwise products only. An einsum over 2x2 is 20 times slower.
        effects = (
            _elements(_to_data(jones(x), index), self._n_feed)
            for jones, index in zip(self.jones_matrices, self._to_data)
        )
        jones = reduce(_matmul, effects)

        # (n_antenna|1, n_time|1, n_freq|1) -> (n_row, n_freq|1)
        def rows(element: Array, ant: np.ndarray) -> Array:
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
