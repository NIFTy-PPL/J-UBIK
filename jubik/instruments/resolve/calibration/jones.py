"""Jones matrices: the direction-independent effects of an antenna.

A `JonesMatrix` models one effect (gain, bandpass, delay, leakage) on the
`JonesAxes` of an observation. `DICalibration` multiplies the effects and
applies them to the model visibilities, see `di_calibration.py`.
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
    """The axes of the Jones matrices of an observation, see `jones_axes`.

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
        The frequencies of the data in Hz.
    """

    feeds: tuple[str, ...]
    antennas: np.ndarray
    times: np.ndarray
    frequencies: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """`(n_feed, n_antenna, n_time, n_frequency)`, a diagonal `JonesMatrix`."""
        return tuple(
            len(a) for a in (self.feeds, self.antennas, self.times, self.frequencies)
        )


def jones_axes(observation: Observation) -> JonesAxes:
    """The feeds, antennas, times and frequencies on which a `JonesMatrix` of
    `observation` lives.

    Stokes I data have one feed `"I"`: a scalar gain per antenna, which is
    exact only if both feeds of an antenna have the same gain.

    Raises
    ------
    ValueError
        If the observation has no antenna and time columns, or has Stokes data
        other than I alone. Jones matrices act on correlation products.
    """
    positions = observation.antenna_positions
    if positions.only_imaging:
        raise ValueError("the observation has no antenna and time columns")
    feeds = _feeds(observation.polarization_labels)
    antennas = np.unique([positions.ant1, positions.ant2])
    return JonesAxes(feeds, antennas, np.unique(positions.time), observation.freq)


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


def join_models(models):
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

    def init(key):  # nifty's `|` of initializers fails on callable ones
        keys = jax.random.split(key, len(models))
        return reduce(or_, (m.init(k) for m, k in zip(models, keys)), {})

    return domain, init


class JonesMatrix(jft.Model):
    """One direction-independent effect: the Jones matrix of every antenna.

    A model from latent parameters to the matrices on the `JonesAxes` of an
    observation, shape `(n_pol, n_antenna, n_time, n_frequency)`. The length
    of the first axis says which kind it is:

    - 1, scalar: one complex gain for all feeds.
    - `n_feed`, diagonal: one complex gain per feed. No mixing of the feeds.
    - 4, full: the elements `(J_11, J_12, J_21, J_22)`, where `J_ab` is the
      response of feed `a` to the signal of feed `b`.

    An axis the effect does not depend on has length 1: a bandpass has
    `n_time = 1`, a gain that is flat over the band has `n_frequency = 1`.
    An effect with its own time or frequency grid interpolates to
    `JonesAxes.times` and `observation.freq` itself, e.g. with
    `jnp.interp`. The latents need names: the domain is a dict.

    `DICalibration` takes any `jft.Model` with this target. This class adds
    a `name` for error messages and for picking the effect out of a list, and
    the shape check where the effect is built. Subclass it with a `__call__`,
    or wrap a function like a `jft.Model`:

    >>> gain = JonesMatrix(
    ...     lambda x: jnp.exp(log_amplitude(x) + 1j * phase(x)),
    ...     name="gain",
    ...     domain=log_amplitude.domain | phase.domain,
    ... )
    """

    def __init__(
        self,
        call: Callable[[dict[str, Array]], Array] | None = None,
        *,
        name: str | None = None,
        **kwargs,
    ):
        super().__init__(call, **kwargs)
        self.name = name
        shape = self.target.shape
        if len(shape) != 4 or shape[0] not in (1, 2, 4):
            raise ValueError(
                f"a Jones matrix is (n_pol, n_antenna, n_time, n_frequency), got {shape}"
            )
