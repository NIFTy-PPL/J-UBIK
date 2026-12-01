"""The bandpass of the antennas: `b = exp(a + 1j * phi)` over frequency.

The response of the receiver chain across the band, a diagonal Jones matrix
that is constant in time. The log-amplitude `a` and the phase `phi` are each
a sum of registered models over frequency: the bandpass is a gain with the
frequency in place of the time.

A constant phase fits the gain as well as the bandpass, and a phase slope
over frequency the delay as well as the bandpass. The priors decide where
such a mode goes.
"""

from ...parse.calibration import BANDPASS_KEY, BandpassConfig
from ..jones import JonesAxes, JonesMatrix
from .gain import build_amplitude_phase


def build_bandpass(
    config: BandpassConfig, axes: JonesAxes, prefix: str = BANDPASS_KEY
) -> JonesMatrix:
    """The bandpass `exp(amplitude + 1j * phase)` of every antenna and feed.

    Parameters
    ----------
    config: BandpassConfig
        The models of the log-amplitude and of the phase over frequency, and
        the reference antenna.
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
    points = axes.frequencies - axes.frequencies[0]
    bandpass = build_amplitude_phase(config, axes, points, prefix)
    return JonesMatrix(
        lambda x: bandpass(x)[:, :, None, :],
        axes=axes,
        name=BANDPASS_KEY,
        domain=bandpass.domain,
        init=bandpass.init,
    )
