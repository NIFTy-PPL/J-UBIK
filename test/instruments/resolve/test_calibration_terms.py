"""The bandpass and the delay, and the terms of a `calibration` config together."""

from dataclasses import dataclass

import jax
import nifty.re as jft
import numpy as np
import pytest
from numpy.testing import assert_allclose

from jubik.instruments.resolve.calibration import (
    DICalibration,
    build_bandpass,
    build_delay,
    build_feed_rotation,
    build_jones_matrices,
    build_leakage,
    jones_axes,
)
from jubik.instruments.resolve.likelihood import build_likelihood
from jubik.instruments.resolve.parse.calibration import (
    MODELS,
    BandpassConfig,
    CalibrationConfig,
    DelayConfig,
    LeakageConfig,
    register_model,
)

from test_di_calibration import fixed
from test_feed_rotation import no_download, with_tables  # noqa: F401, the fixture
from test_gain import ANTENNAS, RNG, TIMES, random_latents, random_obs

jax.config.update("jax_enable_x64", True)

FREQS = np.array([1.0e11, 1.1e11, 1.3e11])
CONSTANT = {"constant": {"prior": ["normal", 0.0, 0.1]}}
WIENER = {"dt": 15, "intercept": [0.0, 1.0], "deviations": [1.0, 0.5]}


def test_bandpass_is_exp_of_amplitude_and_phase_over_frequency():
    obs = random_obs(freqs=FREQS)
    config = BandpassConfig.from_yaml_dict({
        "reference_antenna": 5,
        "log_amplitude": {"mean": ["delta", 0.0], **CONSTANT},
        # intervals of 20 GHz: the first two channels share a value
        "phase": {"piecewise_constant": {"every": 2e10, "prior": ["normal", 0.0, 1.0]}},
    })  # fmt: skip

    bandpass = build_bandpass(config, jones_axes(obs))
    x = random_latents(bandpass)

    assert bandpass.name == "bandpass"
    assert bandpass.target.shape == (2, len(ANTENNAS), 1, len(FREQS))
    phase = x["bandpass_phase_piecewise_constant"][..., [0, 0, 1]]
    phase[:, ANTENNAS.index(5)] = 0.0
    amplitude = 0.1 * x["bandpass_log_amplitude_constant"][..., None]
    amplitude -= amplitude.mean(axis=1, keepdims=True)  # the mean over the antennas is set
    expected = np.exp(amplitude + 1j * phase)
    assert_allclose(bandpass(x)[:, :, 0], expected)


@pytest.mark.parametrize("reference_frequency", [None, 1.1e11])
def test_delay_is_a_phase_slope_over_frequency(reference_frequency):
    obs = random_obs(freqs=FREQS)
    config = DelayConfig.from_yaml_dict({
        "reference_antenna": 0,
        "reference_frequency": reference_frequency,
        "delay": {"constant": {"prior": ["normal", 0.0, 1e-10]}},
    })  # fmt: skip

    delay = build_delay(config, jones_axes(obs))
    x = random_latents(delay)

    assert delay.target.shape == (2, len(ANTENNAS), 1, len(FREQS))
    tau = 1e-10 * x["delay_delay_constant"][..., None]  # (feed, antenna, 1), seconds
    tau[:, ANTENNAS.index(0)] = 0.0
    nu_ref = FREQS.mean() if reference_frequency is None else reference_frequency
    expected = np.exp(2j * np.pi * (FREQS - nu_ref) * tau)
    assert_allclose(delay(x)[:, :, 0], expected)
    if reference_frequency is not None:  # no phase at the reference frequency
        assert_allclose(delay(x)[..., list(FREQS).index(reference_frequency)], 1.0)


def test_gain_bandpass_and_delay_on_the_axes_of_two_spectral_windows():
    low = random_obs(freqs=(1.0e11, 1.1e11))
    high = random_obs(freqs=(1.2e11, 1.3e11))
    config = CalibrationConfig.from_yaml_dict({
        "delay": {"reference_antenna": 0, "delay": {"constant": {"prior": ["normal", 0.0, 1e-10]}}},
        "bandpass": {"log_amplitude": {"mean": ["delta", 0.0], "wiener": {"dt": 1e10, "intercept": [0.0, 0.1], "deviations": [0.1, 0.05]}}},
        "gain": {"reference_antenna": 0, "phase": {"wiener": {"dt": 10, "intercept": [0.0, 1.0], "deviations": [3.0, 1.0]}}},
    })  # fmt: skip

    axes = jones_axes([low, high])
    jones = build_jones_matrices(config, axes)

    assert [j.name for j in jones] == ["gain", "bandpass", "delay"]  # not the YAML order
    x = {k: v for j in jones for k, v in random_latents(j).items()}
    gain, bandpass, delay = (np.asarray(j(x)) for j in jones)
    # one delay per antenna and feed for both windows
    assert x["delay_delay_constant"].shape == (2, len(ANTENNAS))
    for obs in (low, high):
        calibration = DICalibration(obs, jones, fixed(obs.vis, obs.polarization_labels))
        assert set(calibration.domain) == set(x)
        channels = np.searchsorted(axes.frequencies, obs.freq)
        antenna_effect = (gain * bandpass * delay)[..., channels]
        time = np.searchsorted(TIMES, obs.time)
        j1, j2 = (
            antenna_effect[:, np.searchsorted(ANTENNAS, a), time] for a in (obs.ant1, obs.ant2)
        )
        assert_allclose(calibration(x), j1 * obs.vis * j2.conj())
        # at latent zero every term is one: the model visibilities equal the data
        zero = {k: np.zeros(v.shape) for k, v in x.items()}
        assert build_likelihood(obs, calibration).energy(jft.Vector(zero)) == 0.0


LEAKAGE = {
    "mean": ["normal", 0.01, 0.02],
    "constant": {"prior": ["normal", 0.0, 0.05]},
    "antennas": {ANTENNAS[2]: {"constant": {"prior": ["normal", 0.0, 0.2]}}},
}


def test_leakage_is_one_on_the_diagonal_and_d_off_it():
    axes = jones_axes(random_obs())

    leakage = build_leakage(LeakageConfig.from_yaml_dict(LEAKAGE), axes)
    x = random_latents(leakage)

    assert leakage.name == "leakage"
    assert leakage.target.shape == (4, len(ANTENNAS), 1, 1)
    one, d_12, d_21, also_one = leakage(x)[..., 0, 0]
    assert_allclose([one, also_one], 1.0)
    # the latents hold d_12 then d_21, as deviations from the mean over the antennas;
    # both parts use the same config, each with its own latents
    shared = np.delete(np.arange(len(ANTENNAS)), 2)
    parts = []
    for key in ("real", "imag"):
        part = np.empty((2, len(ANTENNAS), 1))
        part[:, shared, 0] = 0.05 * x[f"leakage_{key}_constant"]
        part[:, [2], 0] = 0.2 * x[f"leakage_{key}_{ANTENNAS[2]}_constant"]
        mean = 0.01 + 0.02 * x[f"leakage_{key}_mean"]
        parts.append(part - part.mean(axis=1, keepdims=True) + mean[:, None, None])
    assert not np.allclose(parts[0], parts[1])
    assert_allclose([d_12, d_21], (parts[0] + 1j * parts[1])[..., 0])


def test_all_terms_corrupt_the_full_coherency_as_the_matrix_product():
    obs = with_tables(random_obs())  # RR and LL, antenna positions and field
    config = CalibrationConfig.from_yaml_dict({
        "leakage": LEAKAGE,
        "gain": {"reference_antenna": 0, "phase": {"wiener": {"dt": 10, "intercept": [0.0, 1.0], "deviations": [3.0, 1.0]}}},
        "bandpass": {"log_amplitude": {"mean": ["delta", 0.0], "wiener": {"dt": 1e10, "intercept": [0.0, 0.1], "deviations": [0.1, 0.05]}}},
        "delay": {"reference_antenna": 0, "delay": {"constant": {"prior": ["normal", 0.0, 1e-10]}}},
        "feed_rotation": {"parallactic_angle": 1, "elevation": 0},
    })  # fmt: skip
    axes = jones_axes(obs)
    sky = RNG.normal(size=(4,) + obs.vis.shape[1:]) + 1j * RNG.normal(size=(4,) + obs.vis.shape[1:])

    jones = build_jones_matrices(config, axes)
    jones.append(build_feed_rotation(config.feed_rotation, obs))
    calibration = DICalibration(obs, jones, fixed(sky, ("RR", "LL", "RL", "LR")))
    x = random_latents(calibration)

    assert [j.name for j in jones] == ["gain", "bandpass", "delay", "leakage", "feed_rotation"]
    gain, bandpass, delay, leakage, rotation = (
        np.broadcast_to(j(x), (j.target.shape[0],) + axes.shape[1:]) for j in jones
    )
    predicted = np.asarray(calibration(x))
    for row in range(obs.nrow):
        time = list(TIMES).index(obs.time[row])
        for channel in range(obs.nfreq):

            def antenna_matrix(antenna):  # J = G B K D P
                a = (ANTENNAS.index(antenna), time, channel)
                diagonal = gain[(..., *a)] * bandpass[(..., *a)] * delay[(..., *a)]
                leaks = leakage[(..., *a)].reshape(2, 2)
                return np.diag(diagonal) @ leaks @ np.diag(rotation[(..., *a)])

            rr, ll, rl, lr = sky[:, row, channel]
            measured = (
                antenna_matrix(obs.ant1[row])
                @ np.array([[rr, rl], [lr, ll]])
                @ antenna_matrix(obs.ant2[row]).conj().T
            )
            assert_allclose(predicted[:, row, channel], [measured[0, 0], measured[1, 1]])

    # without all four products of the sky the leakage has nothing to mix
    with pytest.raises(ValueError, match="full_coherency=True"):
        DICalibration(obs, jones, fixed(obs.vis, obs.polarization_labels))


def test_a_model_that_does_not_return_one_value_per_point_raises():
    @dataclass(frozen=True)
    class ScalarConfig:
        @classmethod
        def from_yaml_dict(cls, raw):
            return cls()

    @register_model("scalar", ScalarConfig)
    def build_scalar(config, points, prefix):
        return jft.Model(lambda x: x[prefix], domain={prefix: jft.ShapeWithDtype(())})

    try:
        config = BandpassConfig.from_yaml_dict({"phase": {"scalar": {}}})
        with pytest.raises(ValueError, match=r"'scalar' returns \(\), one value per point"):
            build_bandpass(config, jones_axes(random_obs(freqs=FREQS)))
    finally:
        del MODELS["scalar"]


def test_misfits_raise():
    with pytest.raises(ValueError, match="calibration.bandpass takes"):
        BandpassConfig.from_yaml_dict({"delay": CONSTANT})
    with pytest.raises(ValueError, match="calibration.delay takes"):
        DelayConfig.from_yaml_dict({"reference_antenna": 0})
    with pytest.raises(ValueError, match="calibration.delay takes"):
        DelayConfig.from_yaml_dict({"delay": CONSTANT, "phase": CONSTANT})
    with pytest.raises(ValueError, match=r"calibration.leakage takes the model `constant` only"):
        LeakageConfig.from_yaml_dict({"mean": ["delta", 0.0], "wiener": WIENER})
    with pytest.raises(ValueError, match=r"takes the model `constant` only, got \['constant', 'wiener'\]"):
        LeakageConfig.from_yaml_dict(LEAKAGE | {"antennas": {7: {"wiener": WIENER}}})
    with pytest.raises(ValueError, match="calibration.leakage needs `mean`"):
        LeakageConfig.from_yaml_dict(CONSTANT)
    with pytest.raises(ValueError, match="the leakage mixes two feeds"):
        one_feed = random_obs(polarizations=("RR",))
        build_leakage(LeakageConfig.from_yaml_dict(LEAKAGE), jones_axes(one_feed))
    with pytest.raises(ValueError, match="reference antenna 3 has no data"):
        build_delay(
            DelayConfig.from_yaml_dict({"delay": CONSTANT, "reference_antenna": 3}),
            jones_axes(random_obs()),
        )
