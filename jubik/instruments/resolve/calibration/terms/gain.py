"""The gain and the bandpass of the antennas: `exp(a + 1j * phi)`.

Both are diagonal Jones matrices of the same form. The log-amplitude `a` and
the phase `phi` are each a sum of registered models, see
`jubik.instruments.resolve.parse.calibration`:

- the gain over time, flat over the band,
- the bandpass over frequency, constant in time: the response of the receiver
  chain across the band.

A constant phase fits the gain as well as the bandpass, and a phase slope
over frequency the delay as well as the bandpass. The priors decide where
such a mode goes.
"""

import jax.numpy as jnp
import numpy as np

from ...parse.calibration import (
    BANDPASS_KEY,
    GAIN_KEY,
    LOG_AMPLITUDE_KEY,
    PHASE_KEY,
    AmplitudePhaseConfig,
    BandpassConfig,
    GainConfig,
)
from ..antenna_models import build_antenna_models, free_antennas
from ..jones import JonesAxes, JonesMatrix, join_models


def build_gain(
    config: GainConfig, axes: JonesAxes, prefix: str = GAIN_KEY
) -> JonesMatrix:
    """The gain `exp(log_amplitude + 1j * phase)` of every antenna and feed over time.

    Parameters
    ----------
    config: GainConfig
        The models of the log-amplitude and of the phase over time, and the
        reference antenna, whose phase is zero.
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
    return _amplitude_phase(config, axes, axes.times, 3, GAIN_KEY, prefix)


def build_bandpass(
    config: BandpassConfig, axes: JonesAxes, prefix: str = BANDPASS_KEY
) -> JonesMatrix:
    """The bandpass `exp(log_amplitude + 1j * phase)` of every antenna and feed
    over frequency.

    Parameters
    ----------
    config: BandpassConfig
        The models of the log-amplitude and of the phase over frequency, and
        the reference antenna, whose phase is zero.
    axes: JonesAxes
        The feeds, the antennas and the frequencies of the bandpass. The
        models get the frequencies in Hz above the lowest one, so a `dt` of a
        model is a width in Hz.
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
    return _amplitude_phase(config, axes, axes.frequencies, 2, BANDPASS_KEY, prefix)


def _amplitude_phase(
    config: AmplitudePhaseConfig,
    axes: JonesAxes,
    coordinate: np.ndarray,
    flat_axis: int,
    name: str,
    prefix: str,
) -> JonesMatrix:
    """`exp(log_amplitude + 1j * phase)` with the models along `coordinate`, the
    times or the frequencies of `axes`. `flat_axis` is the axis of the Jones
    matrix the term does not depend on."""
    points = coordinate - coordinate[0]
    amplitude, phase = (
        None
        if section is None
        else build_antenna_models(section, axes, points, f"{prefix}_{key}")
        for section, key in (
            (config.log_amplitude, LOG_AMPLITUDE_KEY),
            (config.phase, PHASE_KEY),
        )
    )
    free = free_antennas(axes, config.reference_antenna)

    def amplitude_phase(x):  # (n_feed, n_antenna, n_points) with the flat axis added
        exponent = 0.0 if amplitude is None else amplitude(x)
        if phase is not None:
            exponent = exponent + 1j * (phase(x) * free)
        return jnp.expand_dims(jnp.exp(exponent), flat_axis)

    domain, init = join_models([m for m in (amplitude, phase) if m is not None])
    return JonesMatrix(amplitude_phase, axes=axes, name=name, domain=domain, init=init)
