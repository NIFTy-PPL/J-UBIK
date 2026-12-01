"""The gain of the antennas: `g = exp(a + 1j * phi)`, a diagonal Jones matrix.

The log-amplitude `a` and the phase `phi` are each a sum of registered models
over time, see `jubik.instruments.resolve.parse.calibration`. `build_antenna_models`
maps the models to the antennas and feeds, `build_gain` joins the two
quantities and sets the phase of the reference antenna to zero.
"""

import jax.numpy as jnp
import numpy as np

from ...parse.calibration import AMPLITUDE_KEY, GAIN_KEY, PHASE_KEY, GainConfig
from ..jones import JonesAxes, JonesMatrix, join_models
from ..antenna_models import antenna_index, build_antenna_models


def build_gain(
    config: GainConfig, axes: JonesAxes, prefix: str = GAIN_KEY
) -> JonesMatrix:
    """The gain `exp(amplitude + 1j * phase)` of every antenna and feed.

    Parameters
    ----------
    config: GainConfig
        The models of the log-amplitude and of the phase, and the reference
        antenna.
    axes: JonesAxes
        The feeds, the antennas and the times of the gain, `jones_axes` of
        the observations that share it.
    prefix: str
        Starts the name of every latent: `<prefix>_<section>_<model>`, and
        `<prefix>_<section>_<antenna>_<model>` for an antenna with its own
        models.

    Returns
    -------
    JonesMatrix
        Diagonal, shape `(n_feed, n_antenna, n_time, 1)`, on `axes`.

    Raises
    ------
    ValueError
        If the reference antenna has no data, or an antenna is given by a
        name the ANTENNA table does not know.
    """
    amplitude, phase = (
        None
        if section is None
        else build_antenna_models(section, axes, f"{prefix}_{key}")
        for section, key in ((config.amplitude, AMPLITUDE_KEY), (config.phase, PHASE_KEY))
    )

    # the reference antenna has zero phase; its latents stay at the prior
    free = np.ones((1, axes.shape[1], 1))
    if config.reference_antenna is not None:
        reference = antenna_index(axes, config.reference_antenna)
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
    return JonesMatrix(gain, axes=axes, name=GAIN_KEY, domain=domain, init=init)
