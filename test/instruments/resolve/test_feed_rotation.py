"""The feed rotation: the parallactic angle and the Jones matrix built from it."""

import astropy.units as u
import jax
import numpy as np
import pytest
from astropy.coordinates import CIRS, FK5, AltAz, EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from numpy.testing import assert_allclose

import jubik.instruments.resolve as rve
from jubik.instruments.resolve.calibration import (
    DICalibration,
    JonesMatrix,
    build_feed_rotation,
    build_jones_matrices,
    jones_axes,
    parallactic_angle_and_elevation,
)
from jubik.instruments.resolve.data.auxiliary_table import AuxiliaryTable
from jubik.instruments.resolve.parse.calibration import (
    CalibrationConfig,
    FeedRotationConfig,
)

from test_di_calibration import fixed
from test_gain import ANTENNAS, TIMES, random_latents, random_obs

jax.config.update("jax_enable_x64", True)

PHASE_CENTER = (1.0, 0.4)  # right ascension and declination in radians
# longitude and latitude in degrees: the VLA, Effelsberg, ALMA, and filler sites
SITES = [(-107.6, 34.1), (6.9, 50.5), (-67.8, -23.0), (0.0, 10.0)]


@pytest.fixture(autouse=True)
def no_download():
    with iers.conf.set_temp("auto_download", False):
        yield


def positions():
    """ITRF positions by antenna id: the ids 0, 2, 5, 7 of `ANTENNAS` are `SITES`."""
    table = np.zeros((max(ANTENNAS) + 1, 3))
    for antenna, (lon, lat) in zip(ANTENNAS, SITES):
        site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, 1000 * u.m)
        table[antenna] = [coordinate.to_value(u.m) for coordinate in site.geocentric]
    return table


def with_tables(obs):
    names = [f"A{i}" for i in range(max(ANTENNAS) + 1)]
    tables = {
        "ANTENNA": AuxiliaryTable({"POSITION": positions(), "NAME": names}),
        "FIELD": AuxiliaryTable({"REFERENCE_DIR": np.array([[PHASE_CENTER]])}),
    }
    return rve.Observation(
        obs.antenna_positions, obs.vis, obs.weight, obs.legacy_polarization, obs.freq, tables
    )


def test_parallactic_angle_is_the_position_angle_of_the_zenith_at_the_source():
    times = TIMES[0] + 3600.0 * np.arange(6)
    table = positions()[ANTENNAS]

    parallactic_angle, elevation = parallactic_angle_and_elevation(table, PHASE_CENTER, times)

    # the same from the horizon frame of astropy, which this module does not use
    obstime = Time(times / 86400.0, format="mjd", scale="utc")
    source = SkyCoord(*PHASE_CENTER, unit=u.rad, frame=FK5(equinox="J2000"))
    assert parallactic_angle.shape == elevation.shape == (len(table), len(times))
    for antenna, position in enumerate(table):
        site = EarthLocation.from_geocentric(*position, unit=u.m)
        horizon = AltAz(obstime=obstime, location=site)
        zenith = SkyCoord(alt=90 * u.deg, az=0 * u.deg, frame=horizon)
        date = CIRS(obstime=obstime)
        expected = source.transform_to(date).position_angle(zenith.transform_to(date))
        difference = np.angle(np.exp(1j * (parallactic_angle[antenna] - expected.rad)))
        assert_allclose(difference, 0.0, atol=5e-4)
        assert_allclose(elevation[antenna], source.transform_to(horizon).alt.rad, atol=5e-4)
    # the source moves: the feeds turn by a visible amount within the hours
    assert np.ptp(parallactic_angle, axis=1).min() > 0.1


def test_circular_feeds_get_opposite_phases_and_mounts_differ_by_antenna():
    obs = with_tables(random_obs())
    config = FeedRotationConfig.from_yaml_dict({
        "parallactic_angle": 1, "elevation": 0, "receptor_angle": 0.1,
        "antennas": {5: {"parallactic_angle": 0}, "A7": {"elevation": -1}, 99: {"elevation": 1}},
    })  # fmt: skip

    rotation = build_feed_rotation(config, obs)

    axes = jones_axes(obs)
    q, e = parallactic_angle_and_elevation(positions()[ANTENNAS], PHASE_CENTER, axes.times)
    psi = q + 0.1
    psi[ANTENNAS.index(5)] = 0.1  # equatorial: the feeds do not turn
    psi[ANTENNAS.index(7)] -= e[ANTENNAS.index(7)]  # Nasmyth, left arm, by name
    assert rotation.name == "feed_rotation" and rotation.domain == {}
    assert rotation.target.shape == (2, len(ANTENNAS), len(TIMES), 1)
    assert_allclose(rotation({})[..., 0], [np.exp(-1j * psi), np.exp(1j * psi)])  # R, L

    # after a gain on the axes that a second observation shares
    gain_config = CalibrationConfig.from_yaml_dict({
        "gain": {"reference_antenna": 0, "phase": {"constant": {"prior": ["normal", 0.0, 1.0]}}},
        "feed_rotation": {"parallactic_angle": 1, "elevation": 0},
    })  # fmt: skip
    other = with_tables(random_obs(times=TIMES + 100.0))
    (gain,) = build_jones_matrices(gain_config, jones_axes([obs, other]))  # no feed rotation
    rotation = build_feed_rotation(gain_config.feed_rotation, obs)
    calibration = DICalibration(obs, [gain, rotation], fixed(obs.vis, obs.polarization_labels))
    x = random_latents(calibration)
    phase = np.angle(np.asarray(gain(x))[0, :, 0, 0]) - q.T  # of R, (time, antenna)
    time = np.searchsorted(TIMES, obs.time)
    ant1, ant2 = (np.searchsorted(ANTENNAS, a) for a in (obs.ant1, obs.ant2))
    expected = np.exp(1j * (phase[time, ant1] - phase[time, ant2]))[:, None] * obs.vis[0]
    assert_allclose(calibration(x)[0], expected)


def test_linear_feeds_get_a_rotation_matrix():
    obs = with_tables(random_obs(polarizations=("XX", "XY", "YX", "YY")))
    config = FeedRotationConfig.from_yaml_dict({"parallactic_angle": 1, "elevation": 0})

    rotation = build_feed_rotation(config, obs)

    q, _ = parallactic_angle_and_elevation(positions()[ANTENNAS], PHASE_CENTER, TIMES)
    assert rotation.target.shape == (4, len(ANTENNAS), len(TIMES), 1)
    assert_allclose(rotation({})[..., 0], [np.cos(q), np.sin(q), -np.sin(q), np.cos(q)])
    # an unpolarized source looks the same to two antennas that turned alike
    unpolarized = np.zeros(obs.vis.shape, complex)
    unpolarized[[0, 3]] = 1.0  # XX and YY
    same_site_values = np.broadcast_to(rotation({})[:, :1], rotation.target.shape)
    same_site = JonesMatrix(lambda x: same_site_values, domain={}, init=lambda key: {})
    turned = DICalibration(obs, [same_site], fixed(unpolarized, obs.polarization_labels))
    assert_allclose(turned({}), unpolarized, atol=1e-12)


def test_misfits_raise():
    config = FeedRotationConfig.from_yaml_dict({"parallactic_angle": 1, "elevation": 0})

    with pytest.raises(ValueError, match="ANTENNA table"):
        build_feed_rotation(config, random_obs())
    with pytest.raises(ValueError, match="circular feeds or both linear feeds"):
        build_feed_rotation(config, with_tables(random_obs(polarizations=("XX",))))
    with pytest.raises(ValueError, match="no antenna named"):
        named = {"parallactic_angle": 1, "elevation": 0, "antennas": {"DA41": {"elevation": 1}}}
        build_feed_rotation(FeedRotationConfig.from_yaml_dict(named), with_tables(random_obs()))
    with pytest.raises(ValueError, match="calibration.feed_rotation takes"):
        FeedRotationConfig.from_yaml_dict({"parallactic_angle": 1})
    with pytest.raises(ValueError, match="calibration.feed_rotation takes"):
        FeedRotationConfig.from_yaml_dict({"parallactic_angle": 1, "elevation": 0, "mount": "x"})
    with pytest.raises(ValueError, match="antennas.5 takes"):
        FeedRotationConfig.from_yaml_dict(
            {"parallactic_angle": 1, "elevation": 0, "antennas": {5: {"mount": 0}}}
        )
