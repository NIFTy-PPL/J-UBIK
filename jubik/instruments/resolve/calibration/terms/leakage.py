"""The leakage of the antennas: `D = [[1, d_12], [d_21, 1]]`.

A feed is not perfectly sensitive to one polarization: feed 1 (R or X) also
picks up the fraction `d_12` of the signal that belongs to feed 2 (L or Y),
and feed 2 the fraction `d_21` of the signal of feed 1. The leakage, or
D-term, is a full Jones matrix with one complex `d_12` and `d_21` per antenna,
constant in time and frequency and typically of a few percent.

The leakage turns unpolarized light into a signal in the cross hands:
`V_12 = (d_p12 + conj(d_q21)) * I` for a baseline `(p, q)` and a source of
Stokes I alone. Only what differs between antennas is measured free of the
sky: the leakage that all antennas share looks like a polarized source. Its
mean over the antennas is therefore an entry of the config, `mean`, set or
learned as one number.
"""

import jax.numpy as jnp
import numpy as np

from ...parse.calibration import IMAG_KEY, LEAKAGE_KEY, REAL_KEY, LeakageConfig
from ..antenna_models import build_antenna_models
from ..jones import JonesAxes, JonesMatrix, join_models


def build_leakage(
    config: LeakageConfig, axes: JonesAxes, prefix: str = LEAKAGE_KEY
) -> JonesMatrix:
    """The leakage `[[1, d_12], [d_21, 1]]` of every antenna.

    Parameters
    ----------
    config: LeakageConfig
        The models of the real and of the imaginary part of `d_12` and
        `d_21`, and their means over the antennas.
    axes: JonesAxes
        The feeds and the antennas. The leakage needs both feeds.
    prefix: str
        Starts the name of every latent, see `build_gain`. The latents of a
        section hold `d_12` first, then `d_21`.

    Returns
    -------
    JonesMatrix
        Full, shape `(4, n_antenna, 1, 1)` with the elements
        `(1, d_12, d_21, 1)`, on `axes`. `DICalibration` needs a sky
        coherency with all four correlation products for it.

    Raises
    ------
    ValueError
        If the data hold one feed, or an antenna is given by a name the
        ANTENNA table does not know.
    """
    if len(axes.feeds) != 2:
        raise ValueError(f"the leakage mixes two feeds, the data hold {axes.feeds}")
    # one point: constant in time; the feed axis of the models is (d_12, d_21)
    real, imag = (
        build_antenna_models(section, axes, np.zeros(1), f"{prefix}_{key}")
        for section, key in ((config.real, REAL_KEY), (config.imag, IMAG_KEY))
    )

    def leakage(x):  # (2, n_antenna, 1) -> (4, n_antenna, 1, 1)
        d_12, d_21 = real(x) + 1j * imag(x)
        one = jnp.ones_like(d_12)
        return jnp.stack([one, d_12, d_21, one])[..., None]

    domain, init = join_models([real, imag])
    return JonesMatrix(leakage, axes=axes, name=LEAKAGE_KEY, domain=domain, init=init)
