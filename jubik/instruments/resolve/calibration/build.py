"""The Jones matrices of an observation, built from a `calibration` config.

`build_jones_matrices` calls the builder of every term the config holds, see
`terms/`, in the order of the matrix product.
"""

from ..data.observation import Observation
from ..parse.calibration import GAIN_KEY, CalibrationConfig
from .jones import JonesMatrix
from .terms.gain import build_gain


def build_jones_matrices(
    config: CalibrationConfig | None, observation: Observation, prefix: str = ""
) -> dict[str, JonesMatrix]:
    """The Jones matrices of `observation`, in the order of the matrix product.

    The order is fixed here, not by the YAML, so that reordering the config
    does not change the physics.

    Parameters
    ----------
    config: CalibrationConfig | None
        The parsed `calibration` entry; None means no calibration.
    observation: Observation
        The data the Jones matrices belong to.
    prefix: str
        Starts the name of every latent. Observations with different prefixes
        have independent Jones matrices.

    Returns
    -------
    dict[str, JonesMatrix]
        The terms the config holds by name, for `DICalibration`. Empty without
        a config.
    """
    jones = {}
    if config is not None and config.gain is not None:
        jones[GAIN_KEY] = build_gain(config.gain, observation, prefix + GAIN_KEY)
    return jones
