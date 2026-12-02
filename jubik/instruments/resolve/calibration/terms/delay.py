"""The delay of the antennas: `k = exp(2j * pi * (nu - nu_ref) * tau)`.

A signal that arrives the time `tau` late at the correlator, because of a
cable or a clock offset, has a phase that grows linearly with the frequency
`nu`. The delay is a diagonal Jones matrix that is constant in time, with one
`tau` per antenna and feed. At the reference frequency `nu_ref` its phase is
zero, so a constant phase belongs to the gain.
"""

import jax.numpy as jnp
import numpy as np

from ...parse.calibration import DELAY_KEY, DelayConfig
from ..antenna_models import build_antenna_models, free_antennas
from ..jones import JonesAxes, JonesMatrix


def build_delay(
    config: DelayConfig, axes: JonesAxes, prefix: str = DELAY_KEY
) -> JonesMatrix:
    """The delay `exp(2j * pi * (nu - nu_ref) * tau)` of every antenna and feed.

    Parameters
    ----------
    config: DelayConfig
        The models of `tau` in seconds, the reference antenna and the
        reference frequency.
    axes: JonesAxes
        The feeds, the antennas and the frequencies of the delay. Without a
        reference frequency in the config, `nu_ref` is the mean of these
        frequencies.
    prefix: str
        Starts the name of every latent, see `build_gain`.

    Returns
    -------
    JonesMatrix
        Diagonal, shape `(n_feed, n_antenna, 1, n_frequency)`, on `axes`.

    Raises
    ------
    ValueError
        If the reference antenna has no data, or an antenna is given by a
        name the ANTENNA table does not know.
    """
    # one point: `tau` is constant in time
    tau = build_antenna_models(config.delay, axes, np.zeros(1), f"{prefix}_{DELAY_KEY}")
    free = free_antennas(axes, config.reference_antenna)
    reference = config.reference_frequency
    reference = axes.frequencies.mean() if reference is None else reference
    turns_per_second = axes.frequencies - reference  # the phase in turns is this times tau

    def delay(x):  # (n_feed, n_antenna, 1) -> (n_feed, n_antenna, 1, n_frequency)
        return jnp.exp(2j * jnp.pi * (tau(x) * free)[..., None] * turns_per_second)

    return JonesMatrix(
        delay, axes=axes, name=DELAY_KEY, domain=tau.domain, init=tau.init
    )
