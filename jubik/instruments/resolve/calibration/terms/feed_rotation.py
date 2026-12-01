"""The feed rotation of the antennas: how the feeds turn against the sky.

An antenna on an alt-azimuth mount turns around its pointing axis while it
tracks a source across the sky. Seen from the source, its feeds rotate by the
parallactic angle `q`, the angle at the source between the direction to the
celestial north pole and the direction to the zenith of the antenna. An
equatorial mount does not rotate, a Nasmyth focus adds or subtracts the
elevation `e`. The angle of the feeds is

    psi = c_q * q + c_e * e + receptor_angle,

and their Jones matrix follows from the feed basis:

    circular (R, L):   diag(exp(-1j * psi), exp(+1j * psi))
    linear (X, Y):     [[cos(psi), sin(psi)], [-sin(psi), cos(psi)]]

The rotation is known from the geometry, it has no latents. It matters for
polarization: the polarized signal of the source rotates with `psi`, the
leakage of the antenna does not, which tells the two apart. For circular
feeds it also is a phase between antennas at different places on Earth, even
in the parallel hands.

The rotation depends on the direction of the field, so it belongs to one
observation and is not shared between a target and its calibrators.
"""

import astropy.units as u
import jax.numpy as jnp
import numpy as np
from astropy.coordinates import CIRS, FK5, EarthLocation, SkyCoord
from astropy.time import Time

from ...data.observation import Observation
from ...parse.calibration import (
    ELEVATION_KEY,
    FEED_ROTATION_KEY,
    PARALLACTIC_ANGLE_KEY,
    RECEPTOR_ANGLE_KEY,
    FeedRotationConfig,
)
from ..antenna_models import antenna_index
from ..jones import JonesMatrix, jones_axes


def parallactic_angle_and_elevation(
    positions: np.ndarray, phase_center, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The parallactic angle and the elevation of a source at antennas.

    Both are geometric: no refraction, no polar motion. The hour angle is the
    Earth rotation angle plus the longitude of the antenna minus the right
    ascension of date, with UT1 from the IERS tables of astropy.

    Parameters
    ----------
    positions: np.ndarray
        The geocentric ITRF positions of the antennas in metres, shape
        `(n_antenna, 3)`.
    phase_center: tuple[float, float]
        Right ascension and declination of the source in radians, J2000.
    times: np.ndarray
        UTC in seconds of the Modified Julian Date, the TIME column of a
        measurement set, shape `(n_time,)`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The parallactic angle, from north through east, and the elevation,
        in radians, each of shape `(n_antenna, n_time)`.
    """
    obstime = Time(np.asarray(times) / 86400.0, format="mjd", scale="utc")
    source = SkyCoord(
        ra=phase_center[0] * u.rad, dec=phase_center[1] * u.rad, frame=FK5(equinox="J2000")
    ).transform_to(CIRS(obstime=obstime))
    site = EarthLocation.from_geocentric(*np.asarray(positions).T, unit=u.m).geodetic
    longitude, latitude = (
        angle.to_value(u.rad)[:, None] for angle in (site.lon, site.lat)
    )
    hour_angle = (
        obstime.earth_rotation_angle("tio").to_value(u.rad) + longitude - source.ra.rad
    )
    declination = source.dec.rad
    parallactic_angle = np.arctan2(
        np.cos(latitude) * np.sin(hour_angle),
        np.sin(latitude) * np.cos(declination)
        - np.cos(latitude) * np.sin(declination) * np.cos(hour_angle),
    )
    sin_elevation = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(
        declination
    ) * np.cos(hour_angle)
    return parallactic_angle, np.arcsin(np.clip(sin_elevation, -1.0, 1.0))


def build_feed_rotation(config: FeedRotationConfig, observation: Observation) -> JonesMatrix:
    """The feed rotation of every antenna of `observation`.

    Parameters
    ----------
    config: FeedRotationConfig
        The coefficients of the parallactic angle and of the elevation and
        the receptor angle, for all antennas and for single ones.
    observation: Observation
        Provides the ITRF positions of the antennas (ANTENNA table), the
        direction of the field (FIELD table) and the times.

    Returns
    -------
    JonesMatrix
        Without latents, on `jones_axes(observation)`. Circular feeds:
        diagonal, shape `(n_feed, n_antenna, n_time, 1)`. Linear feeds: full,
        shape `(4, n_antenna, n_time, 1)`. Put it last in the list of
        `DICalibration`: it acts first on the signal.

    Raises
    ------
    ValueError
        If the observation has no antenna positions or no direction, has one
        linear feed or Stokes I data, or an antenna is given by a name the
        ANTENNA table does not know.
    """
    axes = jones_axes(observation)
    try:
        positions = np.asarray(observation.antenna_coordinates)[axes.antennas]
        phase_center = observation.direction.phase_center
    except (TypeError, KeyError, AttributeError) as error:
        raise ValueError(
            "the feed rotation needs the positions of the antennas (ANTENNA table) "
            "and the direction of the field (FIELD table) of the observation"
        ) from error
    parallactic_angle, elevation = parallactic_angle_and_elevation(
        positions, phase_center, axes.times
    )

    def per_antenna(key):  # (n_antenna, 1)
        values = np.full((len(axes.antennas), 1), getattr(config, key))
        for antenna, own in config.antennas.items():
            index = antenna_index(axes, antenna)
            if index is not None and key in own:
                values[index] = own[key]
        return values

    psi = (
        per_antenna(PARALLACTIC_ANGLE_KEY) * parallactic_angle
        + per_antenna(ELEVATION_KEY) * elevation
        + per_antenna(RECEPTOR_ANGLE_KEY)
    )
    if set(axes.feeds) <= {"R", "L"}:
        elements = [np.exp((-1j if feed == "R" else 1j) * psi) for feed in axes.feeds]
    elif axes.feeds == ("X", "Y"):
        elements = [np.cos(psi), np.sin(psi), -np.sin(psi), np.cos(psi)]
    else:
        raise ValueError(
            f"the feed rotation needs circular feeds or both linear feeds, the data "
            f"hold {axes.feeds}"
        )
    rotation = jnp.asarray(np.stack(elements)[..., None])  # (n_pol, n_antenna, n_time, 1)
    return JonesMatrix(
        lambda x: rotation,
        axes=axes,
        name=FEED_ROTATION_KEY,
        domain={},
        init=lambda key: {},
    )
