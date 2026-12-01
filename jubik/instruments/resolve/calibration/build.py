"""The Jones matrices on `JonesAxes`, built from a `calibration` config.

`build_jones_matrices` calls the builder of every term the config holds, see
`terms/`, in the order of the matrix product.
"""

from ..parse.calibration import GAIN_KEY, CalibrationConfig
from .jones import JonesAxes, JonesMatrix
from .terms.gain import build_gain


def build_jones_matrices(
    config: CalibrationConfig | None, axes: JonesAxes, prefix: str = ""
) -> dict[str, JonesMatrix]:
    """The Jones matrices on `axes`, in the order of the matrix product.

    The order is fixed here, not by the YAML, so that reordering the config
    does not change the physics.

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
    dict[str, JonesMatrix]
        The terms the config holds by name, for `DICalibration`. Empty without
        a config.
    """
    jones = {}
    if config is not None and config.gain is not None:
        jones[GAIN_KEY] = build_gain(config.gain, axes, prefix + GAIN_KEY)
    return jones
