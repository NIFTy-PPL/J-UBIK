"""Jones matrices: the direction-independent effects of an antenna.

A `JonesMatrix` models one effect (gain, bandpass, delay, leakage) on
`JonesAxes`: the feeds, antennas, times and frequencies it has values for.
The axes are not tied to one observation. Observations that share an effect,
e.g. a target and its calibrators, share the axes, see `jones_axes`.
`DICalibration` multiplies the effects and applies them to the model
visibilities of one observation, see `di_calibration.py`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import or_

import jax
import nifty.re as jft
import numpy as np
from jax import Array

from ..data.observation import Observation


@dataclass(frozen=True, eq=False)  # numpy fields do not compare
class JonesAxes:
    """The axes on which Jones matrices live, see `jones_axes`.

    Parameters
    ----------
    feeds: tuple[str, ...]
        The feeds of the data in Jones order: `("R", "L")`, `("X", "Y")`, one
        of the two, or `("I",)` for Stokes I data.
    antennas: np.ndarray
        The antenna ids of the data, sorted.
    times: np.ndarray
        The times of the data, sorted, each once.
    frequencies: np.ndarray
        The frequencies of the data in Hz, sorted, each once.
    antenna_names: tuple[str, ...] | None
        The names of the antennas by id, from the ANTENNA table. None if the
        data have no such table.
    """

    feeds: tuple[str, ...]
    antennas: np.ndarray
    times: np.ndarray
    frequencies: np.ndarray
    antenna_names: tuple[str, ...] | None = None

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """`(n_feed, n_antenna, n_time, n_frequency)`, a diagonal `JonesMatrix`."""
        return tuple(
            len(a) for a in (self.feeds, self.antennas, self.times, self.frequencies)
        )

    def fits(self, shape: tuple[int, ...]) -> bool:
        """Whether a Jones matrix of `shape` lives on these axes."""
        n_feed, *rest = self.shape
        return (
            len(shape) == 4
            and shape[0] in (1, n_feed, n_feed**2)
            and all(s in (1, n) for s, n in zip(shape[1:], rest))
        )


def jones_axes(observations: Observation | Sequence[Observation]) -> JonesAxes:
    """The feeds, antennas, times and frequencies of `observations`, on which
    their Jones matrices live.

    Several observations give the axes of the effects they share: every feed,
    antenna, time and frequency of any of them. A gain built on the axes of a
    target and its calibrators is one process over the whole session, and
    each observation reads it at its own times.

    Stokes I data have one feed `"I"`: a scalar gain per antenna, which is
    exact only if both feeds of an antenna have the same gain.

    Raises
    ------
    ValueError
        If an observation has no antenna and time columns, the observations
        have Stokes data other than I alone, or their ANTENNA tables differ.
        Jones matrices act on correlation products.
    """
    if isinstance(observations, Observation):
        observations = [observations]
    positions = [o.antenna_positions for o in observations]
    if any(p.only_imaging for p in positions):
        raise ValueError("the observation has no antenna and time columns")
    feeds = _feeds([label for o in observations for label in o.polarization_labels])
    antennas = np.unique(np.concatenate([a for p in positions for a in (p.ant1, p.ant2)]))
    times = np.unique(np.concatenate([p.time for p in positions]))
    frequencies = np.unique(np.concatenate([o.freq for o in observations]))
    return JonesAxes(feeds, antennas, times, frequencies, _antenna_names(observations))


def _antenna_names(observations: Sequence[Observation]) -> tuple[str, ...] | None:
    names = None
    for observation in observations:
        try:
            own = tuple(observation.antenna_names)
        except (TypeError, KeyError):  # no auxiliary tables, no ANTENNA table
            continue
        if names is not None and own != names:
            raise ValueError("the observations have different ANTENNA tables")
        names = own
    return names


def coherency_products(
    observation: Observation, full_coherency: bool = False
) -> tuple[str, ...]:
    """The correlation products of the model visibilities of `observation`.

    The data store some of the products of the two feeds of the antennas,
    for example the parallel hands RR and LL of the full coherency
    `[[RR, RL], [LR, LL]]`. A full Jones matrix (leakage) mixes the feeds:
    the measured RR also contains the RL and LR of the model. With
    `full_coherency` the model therefore carries every product of the feed
    basis, the data's products first, then the missing ones in the order of
    the coherency matrix: `("RR", "LL")` becomes `("RR", "LL", "RL", "LR")`.

    `interferometry_response` predicts these products and `DICalibration`
    reads them, so the order has this one owner.

    Parameters
    ----------
    observation: Observation
        Provides the products the data store, `polarization_labels`.
    full_coherency: bool
        False gives the data's products, True adds the missing products of
        the feed basis. Data with all products, or with one feed, are
        unchanged.

    Raises
    ------
    ValueError
        If `full_coherency` is set and the data are Stokes, not correlation
        products of feeds.
    """
    labels = observation.polarization_labels
    if not full_coherency:
        return labels
    feeds = _feeds(labels)
    if len(feeds) == 1:  # one feed, or the pseudo feed of Stokes I data
        return labels
    return labels + tuple(a + b for a in feeds for b in feeds if a + b not in labels)


def _feeds(labels: Sequence[str]) -> tuple[str, ...]:
    """The feeds of the products `labels`, in Jones order."""
    for basis in ("I", "RL", "XY"):  # Stokes I is the product "II" of the feed "I"
        if all(set(label) <= set(basis) for label in labels):
            return tuple(f for f in basis if any(f in label for label in labels))
    raise ValueError(f"no feeds for the polarizations {labels}")


def join_models(
    models: Sequence[jft.Model],
) -> tuple[dict, Callable[[Array], dict[str, Array]]]:
    """The joint domain and initializer of `models` with named latents.

    Raises
    ------
    ValueError
        If a domain is not a dict, or two models name the same latent with
        different shapes.
    """
    domain = {}
    for model in models:
        if not isinstance(model.domain, dict):
            raise ValueError(f"the latents need names, got the domain {model.domain}")
        clash = [k for k, v in model.domain.items() if domain.get(k, v) != v]
        if clash:
            raise ValueError(f"the latents {clash} have two shapes")
        domain |= model.domain

    # nifty's `|` of initializers fails on callable ones
    def init(key: Array) -> dict[str, Array]:
        keys = jax.random.split(key, len(models))
        return reduce(or_, (m.init(k) for m, k in zip(models, keys)), {})

    return domain, init


class JonesMatrix(jft.Model):
    """One direction-independent effect: the Jones matrix of every antenna.

    A model from latent parameters to the matrices on its `axes`, shape
    `(n_pol, n_antenna, n_time, n_frequency)`. The length of the first axis
    says which kind it is:

    - 1, scalar: one complex gain for all feeds.
    - `n_feed`, diagonal: one complex gain per feed. No mixing of the feeds.
    - 4, full: the elements `(J_11, J_12, J_21, J_22)`, where `J_ab` is the
      response of feed `a` to the signal of feed `b`.

    An axis the effect does not depend on has length 1: a bandpass has
    `n_time = 1`, a gain that is flat over the band has `n_frequency = 1`.
    An effect with its own time or frequency grid interpolates to
    `JonesAxes.times` and `JonesAxes.frequencies` itself, e.g. with
    `jnp.interp`. The latents need names: the domain is a dict.

    The matrix carries its `axes`, so `DICalibration` knows where every
    observation finds its antennas, times and frequencies. An effect that a
    target and its calibrators share has their joint axes,
    `jones_axes([target, calibrator])`.

    `DICalibration` takes any `jft.Model` with this target; one without
    `axes` lives on the axes of the observation. This class adds the axes, a
    `name` for error messages and for picking the effect out of a list, and
    the shape check where the effect is built. Subclass it with a `__call__`,
    or wrap a function like a `jft.Model`:

    >>> gain = JonesMatrix(
    ...     lambda x: jnp.exp(log_amplitude(x) + 1j * phase(x)),
    ...     axes=jones_axes(observation),
    ...     name="gain",
    ...     domain=log_amplitude.domain | phase.domain,
    ... )
    """

    def __init__(
        self,
        call: Callable[[dict[str, Array]], Array] | None = None,
        *,
        axes: JonesAxes | None = None,
        name: str | None = None,
        **kwargs,
    ):
        super().__init__(call, **kwargs)
        self.axes, self.name = axes, name
        shape = self.target.shape
        if len(shape) != 4 or shape[0] not in (1, 2, 4):
            raise ValueError(
                f"a Jones matrix is (n_pol, n_antenna, n_time, n_frequency), got {shape}"
            )
        if axes is not None and not axes.fits(shape):
            raise ValueError(
                f"Jones matrix {shape}, its axes (n_feed, n_antenna, n_time, "
                f"n_frequency) are {axes.shape}"
            )
