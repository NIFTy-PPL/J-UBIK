"""Direction-independent calibration: `J_p B_pq J_q^H` per visibility."""

import jax
import jax.numpy as jnp
import nifty.re as jft
import numpy as np
import pytest
from numpy.testing import assert_allclose

import jubik as ju
from jubik.instruments.resolve.calibration import (
    DICalibration,
    JonesMatrix,
    coherency_products,
    jones_axes,
)
from jubik.instruments.resolve.likelihood import build_likelihood

from generate_test_obs import generate_random_obs

jax.config.update("jax_enable_x64", True)

RNG = np.random.default_rng(3)
N_ROW = 40


def random_obs(labels):
    # antenna ids with a gap and repeated, unsorted times
    ant1 = RNG.choice([0, 2, 5], N_ROW)
    ant2 = RNG.choice([2, 5, 7], N_ROW)
    times = RNG.choice([5e9, 5e9 + 10, 5e9 + 30], N_ROW)
    return generate_random_obs(
        np.array([1e11, 1.1e11]), N_ROW, [-1e3, 1e3], [-5, 5],
        ju.polarization.PolarizationType(labels),
        ant1=ant1, ant2=ant2, times=times, rng=RNG,
    )  # fmt: skip


def jones(name, shape):
    """A Jones matrix that returns its complex latent."""
    domain = {name: jft.ShapeWithDtype(shape, complex)}
    return JonesMatrix(lambda x: x[name], domain=domain)


def random_complex(shape):
    return RNG.normal(size=shape) + 1j * RNG.normal(size=shape)


def matrix_of(values, axes, antenna, time, channel):
    """The 2x2 matrix of one antenna, time and channel, values broadcast."""
    n = values.shape[0]
    values = np.broadcast_to(values, (n,) + axes.shape[1:])
    values = values[:, list(axes.antennas).index(antenna), list(axes.times).index(time)]
    values = values[:, channel]
    return values.reshape(2, 2) if n == 4 else np.diag(np.broadcast_to(values, 2))


def expected(obs, terms, sky, sky_labels=None):
    """`J_p B J_q^H` for every row and channel, B filled by `sky_labels`,
    the output in the data's products."""
    axes = jones_axes(obs)
    labels = obs.polarization_labels
    out = np.zeros(obs.vis.shape, complex)
    for row in range(obs.nrow):
        for channel in range(obs.nfreq):
            coherency = np.zeros((2, 2), complex)
            for k, (a, b) in enumerate(sky_labels or labels):
                coherency[axes.feeds.index(a), axes.feeds.index(b)] = sky[k, row, channel]
            time = obs.time[row]
            j_p, j_q = (
                np.linalg.multi_dot(
                    [np.eye(2)] + [matrix_of(t, axes, ant, time, channel) for t in terms]
                )
                for ant in (obs.ant1[row], obs.ant2[row])
            )
            measured = j_p @ coherency @ j_q.conj().T
            for k, (a, b) in enumerate(labels):
                out[k, row, channel] = measured[axes.feeds.index(a), axes.feeds.index(b)]
    return out


def test_axes_are_the_unique_feeds_antennas_and_times():
    axes = jones_axes(random_obs(("LL", "RR")))

    assert axes.feeds == ("R", "L")
    assert_allclose(axes.antennas, [0, 2, 5, 7])
    assert_allclose(axes.times, [5e9, 5e9 + 10, 5e9 + 30])
    assert axes.shape == (2, 4, 3, 2)


def test_diagonal_jones_multiply_the_parallel_hands():
    obs = random_obs(("LL", "RR"))  # not in feed order
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    shapes = {"G": (2, n_ant, n_time, 1), "B": (2, n_ant, 1, n_freq), "T": (1, n_ant, n_time, 1)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    sky = random_complex(obs.vis.shape)

    calibration = DICalibration(obs, {n: jones(n, s) for n, s in shapes.items()}, sky)

    assert_allclose(calibration(x), expected(obs, list(x.values()), sky), rtol=1e-12)


def test_full_jones_mix_the_feeds_in_dict_order():
    obs = random_obs(("XX", "XY", "YX", "YY"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1), "P": (4, 1, n_time, n_freq)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    sky = random_complex(obs.vis.shape)

    calibration = DICalibration(obs, {n: jones(n, s) for n, s in shapes.items()}, sky)

    assert_allclose(calibration(x), expected(obs, list(x.values()), sky), rtol=1e-12)


def test_full_coherency_adds_the_missing_products_of_the_feeds():
    assert coherency_products(random_obs(("LL", "RR"))) == ("LL", "RR")
    assert coherency_products(random_obs(("LL", "RR")), True) == ("LL", "RR", "RL", "LR")
    assert coherency_products(random_obs(("XX", "YY")), True) == ("XX", "YY", "XY", "YX")
    full = ("RR", "RL", "LR", "LL")
    assert coherency_products(random_obs(full), True) == full
    assert coherency_products(random_obs(("RR",)), True) == ("RR",)
    assert coherency_products(random_obs(("I",)), True) == ("I",)


def test_leakage_on_parallel_hands_reads_the_cross_hands_of_the_sky():
    obs = random_obs(("LL", "RR"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    sky_labels = coherency_products(obs, full_coherency=True)
    sky = random_complex((len(sky_labels),) + obs.vis.shape[1:])

    calibration = DICalibration(obs, {n: jones(n, s) for n, s in shapes.items()}, sky)

    assert calibration(x).shape == obs.vis.shape
    assert_allclose(
        calibration(x), expected(obs, list(x.values()), sky, sky_labels), rtol=1e-12
    )
    # without leakage the extra products are not read
    gain = DICalibration(obs, {"G": jones("G", shapes["G"])}, sky)
    assert_allclose(gain(x), expected(obs, [x["G"]], sky, sky_labels), rtol=1e-12)


def test_stokes_i_data_take_a_scalar_gain():
    obs = random_obs(("I",))
    shape = jones_axes(obs).shape
    assert shape[0] == 1
    x = {"G": random_complex(shape)}
    sky = random_complex(obs.vis.shape)

    calibration = DICalibration(obs, {"G": jones("G", shape)}, sky)

    gain = x["G"][0]
    time = np.searchsorted(jones_axes(obs).times, obs.time)
    ant1, ant2 = (np.searchsorted(jones_axes(obs).antennas, a) for a in (obs.ant1, obs.ant2))
    assert_allclose(calibration(x)[0], gain[ant1, time] * sky[0] * gain[ant2, time].conj())


def test_sky_model_joins_the_domain_and_the_likelihood():
    obs = random_obs(("RR", "LL"))
    shape = jones_axes(obs).shape
    # any model with the target of a `JonesMatrix` is an effect
    gain = jft.Model(lambda x: jnp.exp(1j * x["phase"]), domain={"phase": jft.ShapeWithDtype(shape)})
    sky = jft.Model(lambda x: x["s"] * obs.vis, domain={"s": jft.ShapeWithDtype(())})

    calibration = DICalibration(obs, {"G": gain}, sky)
    start = calibration.init(jax.random.PRNGKey(0))

    assert set(start) == {"phase", "s"}
    zero_phase = {"phase": np.zeros(shape), "s": 1.0}
    assert_allclose(calibration(zero_phase), obs.vis)
    assert build_likelihood(obs, calibration).energy(jft.Vector(zero_phase)) == 0.0


def test_misfits_raise():
    obs = random_obs(("RR", "LL"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    sky = np.zeros(obs.vis.shape, complex)

    with pytest.raises(ValueError, match="full_coherency=True"):
        DICalibration(obs, {"D": jones("D", (4, n_ant, 1, 1))}, sky)
    for single in (("RR",), ("I",)):
        one_feed = random_obs(single)
        n = jones_axes(one_feed).shape[1]
        with pytest.raises(ValueError, match="not supported yet"):
            DICalibration(one_feed, {"D": jones("D", (4, n, 1, 1))}, one_feed.vis)
    with pytest.raises(ValueError, match="Jones matrix G"):
        DICalibration(obs, {"G": jones("G", (2, n_ant + 1, 1, 1))}, sky)
    with pytest.raises(ValueError, match="sky coherency"):
        DICalibration(obs, {"G": jones("G", (2, n_ant, 1, 1))}, sky[:1])
    with pytest.raises(ValueError, match="two shapes"):
        clash = {"G": jones("g", (2, n_ant, 1, 1)), "B": jones("g", (2, 1, 1, n_freq))}
        DICalibration(obs, clash, sky)
    with pytest.raises(ValueError, match="n_pol"):
        jones("G", (3, n_ant, 1, 1))
    with pytest.raises(ValueError, match="no feeds"):
        jones_axes(random_obs(("I", "Q", "U", "V")))
    imaging_only = generate_random_obs(
        obs.freq, 5, [-1, 1], [-1, 1], ju.polarization.PolarizationType(("RR", "LL"))
    )
    with pytest.raises(ValueError, match="antenna and time"):
        jones_axes(imaging_only)
