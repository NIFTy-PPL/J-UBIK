"""The gain built from the registered models of a `calibration` config."""

from dataclasses import dataclass

import jax
import nifty.re as jft
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from numpy.testing import assert_allclose

import jubik as ju
from jubik.instruments.resolve.calibration import (
    DICalibration,
    JonesMatrix,
    build_gain,
    build_jones_matrices,
    jones_axes,
)
from jubik.instruments.resolve.likelihood import build_likelihood
from jubik.instruments.resolve.parse.calibration import (
    MODELS,
    CalibrationConfig,
    GainConfig,
    register_model,
)

from generate_test_obs import generate_random_obs
from test_di_calibration import fixed

jax.config.update("jax_enable_x64", True)

RNG = np.random.default_rng(7)
N_ROW = 40
ANTENNAS = [0, 2, 5, 7]  # ids with gaps
TIMES = np.array([5e9, 5e9 + 10, 5e9 + 30])


def random_obs(
    times=TIMES, antennas=ANTENNAS, freqs=(1e11, 1.1e11), polarizations=("RR", "LL")
):
    return generate_random_obs(
        np.array(freqs), N_ROW, [-1e3, 1e3], [-5, 5],
        ju.polarization.PolarizationType(polarizations),
        ant1=RNG.choice(antennas[:-1], N_ROW), ant2=RNG.choice(antennas[1:], N_ROW),
        times=RNG.choice(times, N_ROW), rng=RNG,
    )  # fmt: skip


def random_latents(model):
    return {k: RNG.normal(size=v.shape) for k, v in model.domain.items()}


@dataclass(frozen=True)
class RampConfig:
    slope_std: float

    @classmethod
    def from_yaml_dict(cls, raw):
        return cls(slope_std=float(raw["slope_std"]))


@pytest.fixture
def ramp():
    """A model registered by a test, as a model outside jubik would be."""

    @register_model("ramp", RampConfig)
    def build_ramp(config, points, prefix):
        domain = {prefix: jft.ShapeWithDtype(())}
        return jft.Model(lambda x: config.slope_std * x[prefix] * points, domain=domain)

    yield
    del MODELS["ramp"]


def test_gain_is_exp_of_amplitude_and_phase_with_the_reference_at_zero():
    obs = random_obs()
    config = GainConfig.from_yaml_dict({
        "reference_antenna": 5,
        "log_amplitude": {"mean": ["delta", 0.0], "constant": {"prior": ["normal", 0.0, 0.1]}},
        "phase": {"constant": {"prior": ["normal", 0.5, 2.0]}},
    })  # fmt: skip

    gain = build_gain(config, jones_axes(obs))
    x = random_latents(gain)

    n_feed, n_antenna, n_time, _ = jones_axes(obs).shape
    assert gain.target.shape == (n_feed, n_antenna, n_time, 1)
    # every feed and antenna has its own latent
    assert x["gain_log_amplitude_constant"].shape == (n_feed, n_antenna)
    phase = 0.5 + 2.0 * x["gain_phase_constant"]
    phase[:, ANTENNAS.index(5)] = 0.0
    amplitude = 0.1 * x["gain_log_amplitude_constant"]
    amplitude -= amplitude.mean(axis=1, keepdims=True)  # the mean over the antennas is set
    expected = np.exp(amplitude + 1j * phase)
    assert_allclose(gain(x), np.broadcast_to(expected[..., None, None], gain.target.shape))


def test_a_registered_model_is_selected_by_name_and_adds_to_the_others(ramp):
    obs = random_obs()
    config = GainConfig.from_yaml_dict({
        "phase": {"constant": {"prior": ["normal", 0.0, 1.0]}, "ramp": {"slope_std": 0.01}}
    })  # fmt: skip

    gain = build_gain(config, jones_axes(obs), prefix="eb1_gain")
    x = random_latents(gain)

    seconds = TIMES - TIMES[0]
    phase = (
        x["eb1_gain_phase_constant"][..., None]
        + 0.01 * x["eb1_gain_phase_ramp"][..., None] * seconds
    )
    assert_allclose(gain(x)[..., 0], np.exp(1j * phase))  # phase only: amplitude 1


def test_an_antenna_can_have_its_own_models(ramp):
    obs = random_obs()
    config = GainConfig.from_yaml_dict({
        "log_amplitude": {
            "mean": ["normal", 0.2, 0.5],  # learned, one number per feed
            "constant": {"prior": ["normal", 0.0, 0.1]},
            "antennas": {
                2: {"constant": {"prior": ["normal", 0.0, 3.0]}, "ramp": {"slope_std": 0.01}},
                99: {"constant": {"prior": ["normal", 0.0, 1.0]}},  # no data: ignored
            },
        }
    })  # fmt: skip

    gain = build_gain(config, jones_axes(obs))
    x = random_latents(gain)

    n_feed = 2
    assert x["gain_log_amplitude_constant"].shape == (n_feed, 3)  # antennas 0, 5, 7
    assert x["gain_log_amplitude_2_constant"].shape == (n_feed, 1)
    assert not any("99" in key for key in x)
    seconds = TIMES - TIMES[0]
    expected = np.empty((n_feed, 4, len(TIMES)))
    expected[:, [0, 2, 3]] = 0.1 * x["gain_log_amplitude_constant"][..., None]
    expected[:, 1] = 3.0 * x["gain_log_amplitude_2_constant"] + (
        0.01 * x["gain_log_amplitude_2_ramp"] * seconds
    )
    # the models give the deviations from the mean over antennas and times
    assert x["gain_log_amplitude_mean"].shape == (n_feed,)
    expected -= expected.mean(axis=(1, 2), keepdims=True)
    expected += 0.2 + 0.5 * x["gain_log_amplitude_mean"][:, None, None]
    assert_allclose(gain(x)[..., 0], np.exp(expected))


def test_wiener_starts_at_the_intercept_and_follows_the_walk_between_grid_points():
    config, build = MODELS["wiener"]
    config = config.from_yaml_dict({"dt": 20, "intercept": [0.3, 1.0], "deviations": [2.0, 0.5]})
    points = np.array([0.0, 10.0, 30.0])  # the grid is 0, 15, 30: steps of at most dt

    model = build(config, points, "w")
    x = random_latents(model)

    walk = jft.WienerProcess(
        x0=(0.3, 1.0), sigma=(2.0 / np.sqrt(30), 0.5 / np.sqrt(30)), dt=15.0, name="w", N_steps=2
    )(x)
    assert_allclose(model(x), [walk[0], walk[0] + (walk[1] - walk[0]) * 10 / 15, walk[2]])
    assert_allclose(walk[0], 0.3 + x["w_x0"])

    # at the start fixed, the last point wanders by the deviation
    end = jax.jacfwd(lambda steps: model(x | {"w": steps})[-1])(x["w"])
    deviation = jft.LogNormalPrior(2.0, 0.5, name="w_sigma")(x)
    assert_allclose(np.sum(end**2), deviation**2)


def test_integrated_wiener_leaves_its_line_by_the_deviations_over_the_span():
    config, build = MODELS["integrated_wiener"]
    config = config.from_yaml_dict({
        "dt": 20, "intercept": [0.3, 1.0], "slope": [0.01, 0.002], "deviations": [2.0, 0.5]
    })  # fmt: skip
    points = np.array([0.0, 10.0, 30.0])  # the grid is 0, 15, 30: steps of at most dt

    model = build(config, points, "iw")
    x = random_latents(model)

    value, slope = (config.intercept[0], config.slope[0]) + np.array(
        (config.intercept[1], config.slope[1])
    ) * x["iw_x0"]
    curve = jft.IntegratedWienerProcess(
        x0=(np.array([0.3, 0.01]), np.array([1.0, 0.002])),
        sigma=(2.0 / np.sqrt(30**3 / 3), 0.5 / np.sqrt(30**3 / 3)),
        dt=15.0, name="iw", N_steps=2,
    )(x)[:, 0]  # fmt: skip
    assert_allclose(model(x), [curve[0], curve[0] + (curve[1] - curve[0]) * 10 / 15, curve[2]])
    assert_allclose(model(x)[0], value)

    # at the start fixed, the end value scatters around the line by the deviation
    end = jax.jacfwd(lambda walk: model(x | {"iw": walk})[-1])(x["iw"])
    deviation = jft.LogNormalPrior(2.0, 0.5, name="iw_sigma")(x)
    assert_allclose(np.sum(end**2), deviation**2)
    assert_allclose(
        model(x | {"iw": np.zeros(x["iw"].shape)})[-1], value + slope * 30.0, atol=1e-12
    )


def test_piecewise_constant_has_one_value_per_interval_with_points():
    config, build = MODELS["piecewise_constant"]
    config = config.from_yaml_dict({"every": 60, "prior": ["normal", 0.5, 2.0]})
    points = np.array([0.0, 30.0, 59.0, 60.0, 200.0, 239.0])  # no point in [120, 180)

    model = build(config, points, "p")
    x = random_latents(model)

    assert x["p"].shape == (3,)  # the intervals 0, 1 and 3
    assert_allclose(model(x), (0.5 + 2.0 * x["p"])[[0, 0, 0, 1, 2, 2]])


@pytest.mark.parametrize("points", [[0.0, 5.0, 20.0, 300.0, 310.0], [0.0]])
def test_ornstein_uhlenbeck_has_the_covariance_of_the_process_at_uneven_points(points):
    config, build = MODELS["ornstein_uhlenbeck"]
    config = config.from_yaml_dict({"mean": 0.3, "std": 2.0, "correlation_time": 50.0})
    points = np.array(points)

    model = build(config, points, "ou")

    # the model is `mean + matrix @ xi`, so its covariance is `matrix @ matrix.T`
    latents = jax.tree.map(np.zeros_like, model.init(jax.random.PRNGKey(0)))
    zero, unravel = ravel_pytree(latents)
    matrix = jax.jacfwd(lambda xi: model(unravel(xi)))(zero)
    lag = np.abs(points[:, None] - points[None, :])
    assert_allclose(model(latents), 0.3)
    assert_allclose(matrix @ matrix.T, 2.0**2 * np.exp(-lag / 50.0), atol=1e-12)


def test_the_models_stack_over_feeds_and_antennas():
    obs = random_obs()
    config = GainConfig.from_yaml_dict({
        "log_amplitude": {
            "mean": ["delta", 0.0],
            "ornstein_uhlenbeck": {"mean": 0.0, "std": 0.1, "correlation_time": 20},
        },
        "phase": {"piecewise_constant": {"every": 15, "prior": ["normal", 0.0, 1.0]}},
    })  # fmt: skip

    gain = build_gain(config, jones_axes(obs))
    x = random_latents(gain)

    # one step per gap between times, and the start
    assert x["gain_log_amplitude_ornstein_uhlenbeck"].shape == (2, 4, len(TIMES) - 1)
    assert x["gain_log_amplitude_ornstein_uhlenbeck_x0"].shape == (2, 4)
    assert x["gain_phase_piecewise_constant"].shape == (2, 4, 2)  # 0 and 10 s, then 30 s
    phase = x["gain_phase_piecewise_constant"][..., [0, 0, 1]]
    assert_allclose(np.angle(gain(x)[..., 0]), np.angle(np.exp(1j * phase)))
    assert np.all(np.isfinite(jax.jit(gain)(x)))


def test_the_mean_amplitude_is_set_or_one_learned_number():
    axes = jones_axes(random_obs())
    walk = {"wiener": {"dt": 10, "intercept": [0.3, 1.0], "deviations": [1.0, 0.5]}}

    fixed = build_gain(GainConfig.from_yaml_dict({"log_amplitude": {"mean": ["delta", 0.1], **walk}}), axes)
    learned = build_gain(GainConfig.from_yaml_dict({"log_amplitude": {"mean": ["normal", 0.0, 0.2]}}), axes)

    # set: whatever the models do, the mean over antennas and times stays
    assert "gain_log_amplitude_mean" not in fixed.domain
    log_amplitude = np.log(np.abs(fixed(random_latents(fixed))))
    assert_allclose(log_amplitude.mean(axis=(1, 2, 3)), 0.1)
    assert log_amplitude.std() > 0.1
    # learned, and no models: one flux scale per feed for all antennas and times
    x = random_latents(learned)
    assert set(x) == {"gain_log_amplitude_mean"}
    scale = np.exp(0.2 * x["gain_log_amplitude_mean"])
    assert_allclose(learned(x), np.broadcast_to(scale[:, None, None, None], learned.target.shape))


def test_config_to_likelihood():
    obs = random_obs()
    config = CalibrationConfig.from_yaml_dict({
        "gain": {
            "reference_antenna": 0,
            "log_amplitude": {
                "mean": ["delta", 0.0],
                "wiener": {"dt": 600, "intercept": [0.0, 0.1], "deviations": [0.1, 0.05]},
            },
            "phase": {"wiener": {"dt": 10, "intercept": [0.0, 1.0], "deviations": [3.0, 1.0]}},
        }
    })  # fmt: skip

    jones = build_jones_matrices(config, jones_axes(obs), prefix="eb1_")
    calibration = DICalibration(obs, jones, fixed(obs.vis, obs.polarization_labels))
    likelihood = build_likelihood(obs, calibration)

    assert [j.name for j in jones] == ["gain"]
    start = calibration.init(jax.random.PRNGKey(0))
    assert all(key.startswith("eb1_gain_") for key in start)
    # at latent zero the gain is one: the model visibilities equal the data
    zero = {k: np.zeros(v.shape) for k, v in start.items()}
    assert_allclose(calibration(zero), obs.vis)
    assert likelihood.energy(jft.Vector(zero)) == 0.0
    assert np.isfinite(likelihood.energy(jft.Vector(start)))
    assert build_jones_matrices(None, jones_axes(obs)) == []


def test_observations_share_a_gain_on_joint_axes():
    # calibrator scans around the target scan, an antenna missing in each
    calibrator = random_obs(TIMES[[0, 2]], [0, 2, 5], freqs=(1e11, 1.1e11))
    target = random_obs(TIMES[[1]], [2, 5, 7], freqs=(1.1e11, 1.2e11))
    # one hand only, channels high to low: reads the L gain, keeps its channel order
    left = random_obs(TIMES[[1]], [0, 5, 7], freqs=(1.2e11, 1e11), polarizations=("LL",))
    config = CalibrationConfig.from_yaml_dict({
        "gain": {
            "log_amplitude": {"mean": ["delta", 0.0], "constant": {"prior": ["normal", 0.0, 0.1]}},
            "phase": {"wiener": {"dt": 15, "intercept": [0.0, 1.0], "deviations": [3.0, 1.0]}},
        }
    })  # fmt: skip

    axes = jones_axes([calibrator, target, left])
    (gain_model,) = build_jones_matrices(config, axes)
    # an effect over the three frequencies of the observations
    bandpass = RNG.normal(size=(1, 1, 1, 3)) + 1j * RNG.normal(size=(1, 1, 1, 3))
    bandpass_model = JonesMatrix(
        lambda x: bandpass, axes=axes, name="bandpass", domain={}, init=lambda key: {}
    )

    assert_allclose(axes.antennas, ANTENNAS)
    assert_allclose(axes.times, TIMES)
    assert_allclose(axes.frequencies, [1e11, 1.1e11, 1.2e11])
    x = random_latents(gain_model)
    gain = np.asarray(gain_model(x))  # (feed, antenna, time, 1), one process
    assert axes.feeds == ("R", "L") and not np.allclose(gain[0], gain[1])
    for obs in (calibrator, target, left):
        # an effect of this observation alone, without `axes`: on its own axes
        scale = RNG.normal(size=(1, 3, 1, 1))
        own = jft.Model(lambda x, scale=scale: scale, domain={}, init=lambda key: {})
        sky = fixed(obs.vis, obs.polarization_labels)
        calibration = DICalibration(obs, [gain_model, bandpass_model, own], sky)
        assert calibration.domain == gain_model.domain  # the same latents
        channels = np.searchsorted(axes.frequencies, obs.freq)
        feeds = [axes.feeds.index(label[0]) for label in obs.polarization_labels]
        antenna_effect = gain[feeds] * bandpass[..., channels]
        antenna_effect[:, np.isin(ANTENNAS, jones_axes(obs).antennas)] *= scale
        time = np.searchsorted(TIMES, obs.time)
        j1, j2 = (
            antenna_effect[:, np.searchsorted(ANTENNAS, a), time] for a in (obs.ant1, obs.ant2)
        )
        assert_allclose(calibration(x), j1 * obs.vis * j2.conj())

    with pytest.raises(ValueError, match="gain: the antennas of the data are not on its axes"):
        DICalibration(
            target,
            build_jones_matrices(config, jones_axes(calibrator)),
            fixed(target.vis, target.polarization_labels),
        )


def test_misfits_raise():
    obs = random_obs()
    constant = {"constant": {"prior": ["normal", 0.0, 1.0]}}

    with pytest.raises(ValueError, match=r"unknown models \['wiener_typo'\].*constant"):
        GainConfig.from_yaml_dict({"phase": {"wiener_typo": {}}})
    with pytest.raises(ValueError, match="log_amplitude.*phase"):
        GainConfig.from_yaml_dict({"reference_antenna": 0})
    with pytest.raises(ValueError, match="log_amplitude.*phase"):
        GainConfig.from_yaml_dict({"phase": constant, "bandpass": {}})
    with pytest.raises(ValueError, match="`every` must be positive"):
        GainConfig.from_yaml_dict({"phase": {"piecewise_constant": {"every": 0, "prior": 1}}})
    with pytest.raises(ValueError, match="`std` and `correlation_time` must be positive"):
        GainConfig.from_yaml_dict(
            {"phase": {"ornstein_uhlenbeck": {"mean": 0, "std": 1, "correlation_time": -1}}}
        )
    with pytest.raises(ValueError, match="log_amplitude needs `mean`"):
        GainConfig.from_yaml_dict({"log_amplitude": constant})
    with pytest.raises(ValueError, match="phase takes no `mean`"):
        GainConfig.from_yaml_dict({"phase": {"mean": ["delta", 0.0], **constant}})
    with pytest.raises(ValueError, match="taken"):
        register_model("mean", RampConfig)(lambda *args: None)
    with pytest.raises(ValueError, match="term"):
        CalibrationConfig.from_yaml_dict({"gain_typo": {}})
    with pytest.raises(ValueError, match="taken"):
        register_model("constant", RampConfig)(lambda *args: None)
    with pytest.raises(ValueError, match="taken"):
        register_model("antennas", RampConfig)(lambda *args: None)
    with pytest.raises(ValueError, match="reference antenna 3 has no data"):
        build_gain(GainConfig.from_yaml_dict({"phase": constant, "reference_antenna": 3}), jones_axes(obs))
    with pytest.raises(ValueError, match="no antenna named"):
        build_gain(GainConfig.from_yaml_dict({"phase": constant, "reference_antenna": "DA41"}), jones_axes(obs))
