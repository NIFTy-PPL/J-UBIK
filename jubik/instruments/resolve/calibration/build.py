"""The Jones matrices on `JonesAxes`, built from a `calibration` config.

`build_jones_matrices` calls the builder of every term the config holds, see
`terms/`, in the order of the matrix product.
"""

from ..parse.calibration import (
    BANDPASS_KEY,
    DELAY_KEY,
    GAIN_KEY,
    LEAKAGE_KEY,
    CalibrationConfig,
)
from .jones import JonesAxes, JonesMatrix
from .terms.delay import build_delay
from .terms.gain import build_bandpass, build_gain
from .terms.leakage import build_leakage


def build_jones_matrices(
    config: CalibrationConfig | None, axes: JonesAxes, prefix: str = ""
) -> list[JonesMatrix]:
    """The Jones matrices on `axes`, in the order of the matrix product.

    The order is gain, bandpass, delay, leakage, fixed here and not by the
    YAML, so that reordering the config does not change the physics. The
    leakage does not commute with the others: it acts first on the signal,
    before the electronics of gain, bandpass and delay.

    The feed rotation of the config is not in the list. It depends on the
    direction of the field, so it belongs to one observation, not to `axes`:

    >>> jones = build_jones_matrices(config, jones_axes([target, calibrator]))
    >>> rotation = build_feed_rotation(config.feed_rotation, target)
    >>> vis = DICalibration(target, [*jones, rotation], response)

    Parameters
    ----------
    config: CalibrationConfig | None
        The parsed `calibration` entry; None means no calibration.
    axes: JonesAxes
        Where the Jones matrices live, `jones_axes` of the observations that
        share them: of one observation, or of a target and its calibrators.
    prefix: str
        Starts the name of every latent. Jones matrices with different
        prefixes are independent.

    Returns
    -------
    list[JonesMatrix]
        The terms the config holds, for `DICalibration`. Each has the name of
        its term, e.g. `"gain"`. Empty without a config.
    """
    if config is None:
        return []
    terms = (
        (config.gain, build_gain, GAIN_KEY),
        (config.bandpass, build_bandpass, BANDPASS_KEY),
        (config.delay, build_delay, DELAY_KEY),
        (config.leakage, build_leakage, LEAKAGE_KEY),
    )
    return [build(term, axes, prefix + key) for term, build, key in terms if term is not None]
