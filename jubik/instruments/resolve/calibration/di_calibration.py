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

from ..coherency import SkyCoherency, correlation_indices
from ..data.observation import Observation
from .jones import JonesAxes, join_models, jones_axes

# the axes of a Jones matrix after n_pol
AXES = ("antennas", "times", "frequencies")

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


def _validate_jones(
    jones: jft.Model, position: int, axes: JonesAxes, labels: tuple[str, ...]
) -> None:
    """Raise if the target of `jones` does not fit the data on `axes`."""
    n_feed = len(axes.feeds)
    name = getattr(jones, "name", None) or position
    if len(jones.target.shape) != 4:
        raise ValueError(
            f"Jones matrix {name} has the shape {jones.target.shape}, "
            "it needs four axes (n_pol, n_antenna, n_time, n_frequency)"
        )
    n_pol, *shape = jones.target.shape
    # shortcut: one feed in the bookkeeping, needs the feed basis (R, L) for one hand
    if n_pol == 4 and n_feed == 1:
        raise ValueError(
            f"Jones matrix {name} is full, but the data {labels} hold one "
            f"feed {axes.feeds}: full Jones matrices on single-hand or "
            "Stokes I data are not supported yet, use a scalar one"
        )
    allowed = sorted({1, n_feed, n_feed**2})
    if n_pol not in allowed:
        raise ValueError(
            f"Jones matrix {name} has n_pol {n_pol}, the data with the "
            f"feeds {axes.feeds} allow {allowed}"
        )
    for axis, s, f in zip(AXES, shape, axes.shape[1:], strict=True):
        if s not in (1, f):
            raise ValueError(
                f"Jones matrix {name} has {s} {axis}, the data have {f}: "
                f"the axis needs the length 1 or {f}"
            )


class DICalibration(jft.Model):
    """The sky coherency as the antennas measure it, `J_p B_pq J_q^H`.

    The Jones matrix of antenna `p` is the product of `jones_matrices` in the
    order of the list, at the time and the frequencies of the visibility. The
    last entry acts first on the signal, the first entry sits next to the
    correlator. `p` is `ant1` of the row, `q` is `ant2`. If no entry is full,
    the visibility `ab` reduces to `g_pa * B_ab * conj(g_qb)`.

    Two models that name the same latent with the same shape share it: it is
    one parameter, which both read. Only its starting value depends on the
    order: `init` takes it from the last model that names it, the sky last.

    Parameters
    ----------
    observation: Observation
        Provides the antennas, times, frequencies and polarizations of the
        data. Baselines must share their time stamps: the time axis has one
        entry per distinct time.
    jones_matrices: Sequence[jft.Model]
        The effects in the order of the matrix product. Each has the target
        of a `JonesMatrix`.
    sky_coherency: SkyCoherency
        The uncorrupted model visibilities, labelled with the correlation of
        each entry of the first axis, in any order. It holds at least the
        data's correlations, and all correlations of the data's feeds if a
        Jones matrix is full: leakage on data without cross hands needs
        `interferometry_response(..., full_coherency=True)`. Correlations of
        feeds the data do not have are not read, see `correlation_indices`.
        The model of `interferometry_response` for self-calibration, with
        named latents (`sky_key`). A fixed model for a calibration step,
        wrapped in a `SkyCoherency` with its `polarization_labels`. The output
        has the data's products in the data's order.
    axes: JonesAxes | None
        The axes of `jones_matrices`. None for those of `observation` alone.
        Jones matrices that several observations share live on
        `jones_axes([observation, ...])`; each row of the data reads them at
        its antennas, time and frequencies.

    Raises
    ------
    TypeError
        If the sky coherency is not a `SkyCoherency`: without labels it is
        unknown which correlation each entry holds.
    ValueError
        If the data are not on the axes, a Jones matrix does not fit the
        axes, the sky coherency does not fit the observation,
        a full Jones matrix meets a sky coherency without all four correlations,
        or two models name the same latent with different shapes.

    Examples
    --------
    >>> vis = DICalibration(obs, [leakage, gain, bandpass], response)  # J = D G B
    >>> lh = build_likelihood(obs, vis)

    Leakage on data with the parallel hands only, RR and LL; the response also
    predicts RL and LR:

    >>> response = interferometry_response(obs, grid, backend, sky_key="sky", full_coherency=True)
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
        sky_coherency: SkyCoherency,
        axes: JonesAxes | None = None,
    ):
        axes = jones_axes(observation) if axes is None else axes
        n_feed = len(axes.feeds)
        labels = observation.polarization_labels
        if not isinstance(sky_coherency, SkyCoherency):
            raise TypeError(
                "the sky coherency must say which correlation each entry holds: pass the "
                "model of `interferometry_response`, or wrap a fixed model in a "
                f"`SkyCoherency` with its `polarization_labels`, got {type(sky_coherency)}"
            )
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
        jones_matrices = list(jones_matrices)
        if not jones_matrices:
            raise ValueError("needs Jones matrices")
        domain, init = join_models([*jones_matrices, sky_coherency])
        for position, jones in enumerate(jones_matrices):
            _validate_jones(jones, position, axes, labels)
        # each correlation is read by its label, in whatever order the sky holds them
        sky_indices = correlation_indices(sky_coherency, observation)
        # the visibility `k` is the product of the feeds `a` of ant1, `b` of ant2
        feed = axes.feeds.index
        self._products = [(feed(label[0]), feed(label[-1])) for label in labels]
        self._sky_index = {(feed(a), feed(b)): k for (a, b), k in sky_indices.items()}
        full = any(m.target.shape[0] == n_feed**2 > 1 for m in jones_matrices)
        if full and len(sky_indices) != n_feed**2:
            raise ValueError(
                f"a full Jones matrix mixes the feeds {axes.feeds}: the sky coherency "
                f"needs all their correlations, not {sky_coherency.polarization_labels}; "
                "build the response with `full_coherency=True`"
            )

        self._n_feed = n_feed
        self.jones_matrices = jones_matrices
        self.sky_coherency = sky_coherency

        super().__init__(domain=domain, init=init)

    def __call__(self, x: dict[str, Array]) -> Array:
        # A matrix is the dict `{(a, b): J_ab}` of its non-zero elements, so XLA
        # sees elementwise products only. An einsum over 2x2 is 20 times slower.
        effects = (_elements(j(x), self._n_feed) for j in self.jones_matrices)
        jones = reduce(_matmul, effects)

        # (n_antenna|1, n_time|1, n_freq|1) -> (n_row|1, n_freq|1)
        def rows(element: Array, ant: np.ndarray) -> Array:
            if self._freq is not None and element.shape[2] > 1:
                element = element[:, :, self._freq]
            if element.shape[:2] == (1, 1):
                return element[0:1, 0]
            a = 0 if element.shape[0] == 1 else ant
            t = 0 if element.shape[1] == 1 else self._time
            return element[a, t]

        jones1 = {k: rows(v, self._ant1) for k, v in jones.items()}
        jones2 = {k: rows(v.conj(), self._ant2) for k, v in jones.items()}
        sky = self.sky_coherency(x)

        # sum over c, d of J_p[a, c] B[c, d] conj(J_q[b, d])
        def measured(a: int, b: int) -> Array:
            terms = (
                u * sky[self._sky_index[c, d]] * v
                for (a_, c), u in jones1.items() if a_ == a
                for (b_, d), v in jones2.items() if b_ == b
            )  # fmt: skip
            return reduce(add, terms)

        return jnp.stack([measured(a, b) for a, b in self._products])
