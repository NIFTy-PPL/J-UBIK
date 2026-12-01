"""The gain of the antennas: `g = exp(a + 1j * phi)`, a diagonal Jones matrix.

The log-amplitude `a` and the phase `phi` are each a sum of registered models
over time, see `jubik.instruments.resolve.parse.calibration`.
`build_antenna_models` maps the models to the antennas and feeds,
`build_amplitude_phase` joins the two and sets the phase of the reference
antenna to zero.
"""

import jax.numpy as jnp
import nifty.re as jft
import numpy as np

from ...parse.calibration import (
    AMPLITUDE_KEY,
    GAIN_KEY,
    PHASE_KEY,
    AmplitudePhaseConfig,
    GainConfig,
)
from ..antenna_models import build_antenna_models, free_antennas
from ..jones import JonesAxes, JonesMatrix, join_models


def build_amplitude_phase(
    config: AmplitudePhaseConfig, axes: JonesAxes, points: np.ndarray, prefix: str
) -> jft.Model:
    """`exp(amplitude + 1j * phase)` of every feed and antenna at `points`,
    shape `(n_feed, n_antenna, n_points)`. The phase of the reference antenna
    is zero.

    The gain has this form over time, the bandpass over frequency.
    """
    amplitude, phase = (
        None
        if section is None
        else build_antenna_models(section, axes, points, f"{prefix}_{key}")
        for section, key in ((config.amplitude, AMPLITUDE_KEY), (config.phase, PHASE_KEY))
    )
    free = free_antennas(axes, config.reference_antenna)

    def amplitude_phase(x):
        exponent = 0.0 if amplitude is None else amplitude(x)
        if phase is not None:
            exponent = exponent + 1j * (phase(x) * free)
        return jnp.exp(exponent)

    domain, init = join_models([m for m in (amplitude, phase) if m is not None])
    return jft.Model(amplitude_phase, domain=domain, init=init)


def build_gain(
    config: GainConfig, axes: JonesAxes, prefix: str = GAIN_KEY
) -> JonesMatrix:
    """The gain `exp(amplitude + 1j * phase)` of every antenna and feed.

    Parameters
    ----------
    config: GainConfig
        The models of the log-amplitude and of the phase over time, and the
        reference antenna.
    axes: JonesAxes
        The feeds, the antennas and the times of the gain, `jones_axes` of
        the observations that share it. The models get the times in seconds
        after the first one.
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
    gain = build_amplitude_phase(config, axes, axes.times - axes.times[0], prefix)
    return JonesMatrix(
        lambda x: gain(x)[..., None],
        axes=axes,
        name=GAIN_KEY,
        domain=gain.domain,
        init=gain.init,
    )
