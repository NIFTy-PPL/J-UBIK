"""Jones matrices: the direction-independent effects of an antenna.

A `JonesMatrix` models one effect (gain, bandpass, delay, leakage) on the
`JonesAxes` of an observation. `DICalibration` multiplies the effects and
applies them to the model visibilities, see `di_calibration.py`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from operator import or_

import jax
import nifty.re as jft
import numpy as np
from jax import Array

from ..coherency import feeds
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
    feed_basis = feeds(observation.polarization_labels)
    antennas = np.unique([positions.ant1, positions.ant2])
    return JonesAxes(feed_basis, antennas, np.unique(positions.time), observation.freq)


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
        if len(shape) != 4:
            raise ValueError(
                f"a Jones matrix is (n_pol, n_antenna, n_time, n_frequency), got {shape}"
            )
        if shape[0] not in (1, 2, 4):
            raise ValueError(
                f"a Jones matrix has n_pol 1 (scalar), 2 (diagonal) or 4 (full), "
                f"got {shape[0]}"
            )
