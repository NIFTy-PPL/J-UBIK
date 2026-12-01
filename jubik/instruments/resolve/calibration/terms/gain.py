"""The gain of the antennas: `g = exp(a + 1j * phi)`, a diagonal Jones matrix.

The log-amplitude `a` and the phase `phi` are each a sum of registered models
over time, see `jubik.instruments.resolve.parse.calibration`. `build_quantity`
maps the models to the antennas and feeds, `build_gain` joins the two
quantities and sets the phase of the reference antenna to zero.
"""

import jax.numpy as jnp
import numpy as np

from ...data.observation import Observation
from ...parse.calibration import AMPLITUDE_KEY, GAIN_KEY, PHASE_KEY, GainConfig
from ..jones import JonesMatrix, join_models, jones_axes
from ..quantity import antenna_index, build_quantity


def build_gain(
    config: GainConfig, observation: Observation, prefix: str = GAIN_KEY
) -> JonesMatrix:
    """The gain `exp(amplitude + 1j * phase)` of every antenna and feed.

    Parameters
    ----------
    config: GainConfig
        The models of the log-amplitude and of the phase, and the reference
        antenna.
    observation: Observation
        Provides the feeds, the antennas and the times, see `jones_axes`.
    prefix: str
        Starts the name of every latent: `<prefix>_<quantity>_<model>`, and
        `<prefix>_<quantity>_<antenna>_<model>` for an antenna with its own
        models.

    Returns
    -------
    JonesMatrix
        Diagonal, shape `(n_feed, n_antenna, n_time, 1)`.

    Raises
    ------
    ValueError
        If the reference antenna has no data in the observation, or an
        antenna is given by a name the observation does not know.
    """
    axes = jones_axes(observation)
    amplitude, phase = (
        None
        if section is None
        else build_quantity(section, observation, axes, f"{prefix}_{key}")
        for section, key in ((config.amplitude, AMPLITUDE_KEY), (config.phase, PHASE_KEY))
    )

    # the reference antenna has zero phase; its latents stay at the prior
    free = np.ones((1, axes.shape[1], 1))
    if config.reference_antenna is not None:
        reference = antenna_index(observation, axes, config.reference_antenna)
        if reference is None:
            raise ValueError(
                f"the reference antenna {config.reference_antenna!r} has no data"
            )
        free[0, reference] = 0.0

    def gain(x):
        exponent = 0.0 if amplitude is None else amplitude(x)
        if phase is not None:
            exponent = exponent + 1j * (phase(x) * free)
        return jnp.exp(exponent)[..., None]

    models = [m for m in (amplitude, phase) if m is not None]
    domain, init = join_models(models)
    return JonesMatrix(gain, domain=domain, init=init)
