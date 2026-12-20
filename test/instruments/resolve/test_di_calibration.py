"""Direction-independent calibration: `J_p B_pq J_q^H` per visibility."""

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import nifty.re as jft
import numpy as np
import pytest
from numpy.testing import assert_allclose

import jubik as ju
import jubik.instruments.resolve as rve
from astropy import units as u
from astropy.coordinates import SkyCoord
from jubik.instruments.resolve.calibration import DICalibration, JonesMatrix, jones_axes
from jubik.instruments.resolve.coherency import SkyCoherency, correlation_indices
from jubik.instruments.resolve.conventions import RESPONSE_SPATIAL_UNIT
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
    return JonesMatrix(lambda x: x[name], name=name, domain=domain)


def random_complex(shape):
    return RNG.normal(size=shape) + 1j * RNG.normal(size=shape)


def fixed(values, labels):
    """A sky coherency without latents, its planes the products `labels`."""
    return SkyCoherency(
        lambda x: values, domain={}, init=lambda key: {}, polarization_labels=labels
    )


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

    calibration = DICalibration(
        obs, [jones(n, s) for n, s in shapes.items()], fixed(sky, obs.polarization_labels)
    )

    assert_allclose(calibration(x), expected(obs, list(x.values()), sky), rtol=1e-12)


def test_singleton_antenna_and_time_axes_match_values_and_gradients():
    obs = random_obs(("LL", "RR"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    sky_labels = ("LL", "RR", "RL", "LR")
    sky = random_complex((4,) + obs.vis.shape[1:])
    sky_model = fixed(sky, sky_labels)

    for n_pol, na, nt, nf in (
        (1, 1, 1, 1),
        (1, 1, n_time, 1),
        (2, 1, 1, 1),
        (2, 1, 1, n_freq),
        (2, n_ant, 1, n_freq),
        (2, 1, n_time, 1),
        (2, n_ant, n_time, 1),
        (4, 1, 1, 1),
        (4, n_ant, 1, 1),
    ):
        shape = (n_pol, na, nt, nf)
        domain = {
            "re": jft.ShapeWithDtype(shape, float),
            "im": jft.ShapeWithDtype(shape, float),
        }
        init = lambda key, shape=shape: {"re": jnp.zeros(shape), "im": jnp.zeros(shape)}
        effect = JonesMatrix(
            lambda x: x["re"] + 1j * x["im"], name="J", domain=domain, init=init
        )
        full_effect = JonesMatrix(
            lambda x: jnp.broadcast_to(x["re"] + 1j * x["im"], (n_pol, n_ant, n_time, n_freq)),
            name="J_full",
            domain=domain,
            init=init,
        )
        cal = DICalibration(obs, [effect], sky_model)
        ref = DICalibration(obs, [full_effect], sky_model)

        x = {"re": RNG.normal(size=shape), "im": RNG.normal(size=shape)}
        vis = jax.jit(cal)(x)
        assert vis.shape == obs.vis.shape
        assert_allclose(vis, expected(obs, [x["re"] + 1j * x["im"]], sky, sky_labels), rtol=1e-12)

        energy = build_likelihood(obs, cal).energy
        grad = jax.jit(jax.grad(energy))(x)
        ref_grad = jax.jit(jax.grad(build_likelihood(obs, ref).energy))(x)
        for key in ("re", "im"):
            assert grad[key].shape == shape
            assert_allclose(grad[key], ref_grad[key], rtol=1e-12)
        if (n_pol, na, nt, nf) in ((1, 1, 1, 1), (4, n_ant, 1, 1)):
            check_grads(energy, (x,), order=1, modes=("rev",))


def test_full_jones_mix_the_feeds_in_list_order():
    obs = random_obs(("XX", "XY", "YX", "YY"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1), "P": (4, 1, n_time, n_freq)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    sky = random_complex(obs.vis.shape)

    calibration = DICalibration(
        obs, [jones(n, s) for n, s in shapes.items()], fixed(sky, obs.polarization_labels)
    )

    assert_allclose(calibration(x), expected(obs, list(x.values()), sky), rtol=1e-12)


def test_leakage_on_parallel_hands_reads_the_cross_hands_of_the_sky():
    obs = random_obs(("LL", "RR"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    sky_labels = ("LL", "RR", "RL", "LR")  # the order of full_coherency
    sky = random_complex((len(sky_labels),) + obs.vis.shape[1:])

    calibration = DICalibration(
        obs, [jones(n, s) for n, s in shapes.items()], fixed(sky, sky_labels)
    )

    assert calibration(x).shape == obs.vis.shape
    assert_allclose(
        calibration(x), expected(obs, list(x.values()), sky, sky_labels), rtol=1e-12
    )
    # without leakage the extra products are not read
    gain = DICalibration(obs, [jones("G", shapes["G"])], fixed(sky, sky_labels))
    assert_allclose(gain(x), expected(obs, [x["G"]], sky, sky_labels), rtol=1e-12)


def test_leakage_on_the_response_of_a_polarized_point_source():
    # data stored as LL, RR: not in the order of the coherency matrix
    obs = random_obs(("LL", "RR"))
    _, n_ant, n_time, _ = jones_axes(obs).shape
    center = SkyCoord(ra=np.nan * u.rad, dec=np.nan * u.rad)
    fov = u.Quantity([8, 8], u.arcsec)  # Nyquist above the longest baseline
    grid = ju.Grid(
        spatial=ju.wcs.WcsAstropy(center=center, shape=(32, 32), fov=fov),
        spectral=ju.color.Color.from_central_frequencies(obs.freq),
        polarization=ju.polarization.PolarizationType(("I", "Q", "U", "V")),
    )
    response = rve.interferometry_response(
        obs, grid, rve.parse.FinufftSettings(epsilon=1e-12),
        sky_key="sky", full_coherency=True,
    )  # fmt: skip
    # a point source in the phase center has the same visibility on every row
    i, q, u_, v = 1.0, 0.3, -0.4, 0.2
    dvol = grid.spatial.dvol.to(RESPONSE_SPATIAL_UNIT**2).value
    image = np.zeros(grid.shape)
    image[:, 0, :, 16, 16] = np.array([i, q, u_, v])[:, None] / dvol
    # the coherency of circular feeds, written out
    planes = {"RR": i + v, "RL": q + 1j * u_, "LR": q - 1j * u_, "LL": i - v}
    sky = np.stack([np.full(obs.vis.shape[1:], value) for value in planes.values()])
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}

    calibration = DICalibration(obs, [jones(n, s) for n, s in shapes.items()], response)

    assert_allclose(
        calibration(x | {"sky": image}),
        expected(obs, list(x.values()), sky, tuple(planes)),
        rtol=1e-9,
    )


def test_the_sky_planes_are_read_by_their_labels_in_any_order():
    # anpo's case: data stored as LL, RR, a sky in the order of the coherency
    # matrix, as a measurement set stores it
    obs = random_obs(("LL", "RR"))
    _, n_ant, n_time, _ = jones_axes(obs).shape
    shapes = {"D": (4, n_ant, 1, 1), "G": (2, n_ant, n_time, 1)}
    x = {name: random_complex(shape) for name, shape in shapes.items()}
    matrices = [jones(n, s) for n, s in shapes.items()]
    matrix_order = ("RR", "RL", "LR", "LL")
    sky = random_complex((4,) + obs.vis.shape[1:])
    response_order = ("LL", "RR", "RL", "LR")
    reordered = [matrix_order.index(p) for p in response_order]

    in_matrix_order = DICalibration(obs, matrices, fixed(sky, matrix_order))
    in_response_order = DICalibration(
        obs, matrices, fixed(sky[reordered], response_order)
    )

    reference = expected(obs, list(x.values()), sky, matrix_order)
    assert_allclose(in_matrix_order(x), reference, rtol=1e-12)
    assert_allclose(in_response_order(x), reference, rtol=1e-12)


def test_correlation_indices_read_only_the_feeds_of_the_data():
    matrix_order = ("RR", "RL", "LR", "LL")
    for labels, indices in (
        (("RR", "LL"), {("R", "R"): 0, ("R", "L"): 1, ("L", "R"): 2, ("L", "L"): 3}),
        (("RR",), {("R", "R"): 0}),
        (("LL",), {("L", "L"): 3}),
    ):
        obs = random_obs(labels)
        sky = fixed(np.zeros((4,) + obs.vis.shape[1:]), matrix_order)
        assert correlation_indices(sky, obs) == indices
    stokes_i = random_obs(("I",))
    assert correlation_indices(fixed(stokes_i.vis, ("I",)), stokes_i) == {("I", "I"): 0}

    stokes = random_obs(("I", "Q", "U", "V"))
    with pytest.raises(ValueError, match="no feeds"):
        correlation_indices(fixed(stokes.vis, stokes.polarization_labels), stokes)
    rr = random_obs(("RR",))
    for other in (("XX",), ("I",), ("RR", "Q")):
        sky = fixed(np.zeros((len(other),) + rr.vis.shape[1:]), other)
        with pytest.raises(ValueError, match="different feeds"):
            correlation_indices(sky, rr)


def test_single_hand_data_read_their_hand_of_a_full_sky():
    obs = random_obs(("RR",))
    shape = jones_axes(obs).shape
    x = {"G": random_complex(shape)}
    rr_last = ("LL", "RL", "LR", "RR")
    sky = random_complex((4,) + obs.vis.shape[1:])

    calibration = DICalibration(obs, [jones("G", shape)], fixed(sky, rr_last))

    assert_allclose(calibration(x), expected(obs, [x["G"]], sky[3:], ("RR",)), rtol=1e-12)


def test_stokes_i_data_take_a_scalar_gain():
    obs = random_obs(("I",))
    shape = jones_axes(obs).shape
    assert shape[0] == 1
    x = {"G": random_complex(shape)}
    sky = random_complex(obs.vis.shape)

    calibration = DICalibration(obs, [jones("G", shape)], fixed(sky, ("I",)))

    gain = x["G"][0]
    time = np.searchsorted(jones_axes(obs).times, obs.time)
    ant1, ant2 = (np.searchsorted(jones_axes(obs).antennas, a) for a in (obs.ant1, obs.ant2))
    assert_allclose(calibration(x)[0], gain[ant1, time] * sky[0] * gain[ant2, time].conj())


def test_sky_model_joins_the_domain_and_the_likelihood():
    obs = random_obs(("RR", "LL"))
    shape = jones_axes(obs).shape
    # any model with the target of a `JonesMatrix` is an effect
    gain = jft.Model(lambda x: jnp.exp(1j * x["phase"]), domain={"phase": jft.ShapeWithDtype(shape)})
    sky = SkyCoherency(
        lambda x: x["s"] * obs.vis,
        domain={"s": jft.ShapeWithDtype(())},
        polarization_labels=obs.polarization_labels,
    )

    calibration = DICalibration(obs, [gain], sky)
    start = calibration.init(jax.random.PRNGKey(0))

    assert set(start) == {"phase", "s"}
    zero_phase = {"phase": np.zeros(shape), "s": 1.0}
    assert_allclose(calibration(zero_phase), obs.vis)
    assert build_likelihood(obs, calibration).energy(jft.Vector(zero_phase)) == 0.0


def test_misfits_raise():
    obs = random_obs(("RR", "LL"))
    _, n_ant, n_time, n_freq = jones_axes(obs).shape
    zeros = np.zeros(obs.vis.shape, complex)
    sky = fixed(zeros, obs.polarization_labels)

    with pytest.raises(ValueError, match="full_coherency=True"):
        DICalibration(obs, [jones("D", (4, n_ant, 1, 1))], sky)
    for single in (("RR",), ("I",)):
        one_feed = random_obs(single)
        n = jones_axes(one_feed).shape[1]
        with pytest.raises(ValueError, match="not supported yet"):
            sky_one = fixed(one_feed.vis, one_feed.polarization_labels)
            DICalibration(one_feed, [jones("D", (4, n, 1, 1))], sky_one)
    with pytest.raises(ValueError, match=f"G has {n_ant + 1} antennas.* 1 or {n_ant}"):
        DICalibration(obs, [jones("G", (2, n_ant + 1, 1, 1))], sky)
    with pytest.raises(ValueError, match=f"G has 3 frequencies.* 1 or {n_freq}"):
        DICalibration(obs, [jones("G", (2, 1, 1, 3))], sky)
    three_axes = jft.Model(lambda x: x["g"], domain={"g": jft.ShapeWithDtype((n_ant, 1, 1))})
    with pytest.raises(ValueError, match="0 has the shape .* four axes"):
        DICalibration(obs, [three_axes], sky)
    three_pols = jft.Model(lambda x: x["g"], domain={"g": jft.ShapeWithDtype((3, n_ant, 1, 1))})
    with pytest.raises(ValueError, match=r"0 has n_pol 3, .* allow \[1, 2, 4\]"):
        DICalibration(obs, [three_pols], sky)
    gain = [jones("G", (2, n_ant, 1, 1))]
    with pytest.raises(TypeError, match="SkyCoherency"):
        DICalibration(obs, gain, zeros)
    with pytest.raises(ValueError, match=r"misses \['LL'\]"):
        DICalibration(obs, gain, fixed(zeros[:1], ("RR",)))
    with pytest.raises(ValueError, match="different feeds"):
        DICalibration(obs, gain, fixed(np.zeros((3,) + zeros.shape[1:]), ("RR", "LL", "XX")))
    with pytest.raises(ValueError, match="rows and channels differ"):
        DICalibration(obs, gain, fixed(zeros[:, 1:], obs.polarization_labels))
    with pytest.raises(ValueError, match="a label appears twice"):
        fixed(zeros, ("RR", "RR"))
    with pytest.raises(ValueError, match="1 polarization labels .* for a first axis of 2"):
        fixed(zeros, ("RR",))
    with pytest.raises(TypeError, match="tuple of labels"):
        fixed(zeros[:1], "RR")
    for typo in ("R", "", "RLR"):  # the letters of a feed basis, but no correlation
        with pytest.raises(ValueError, match="unknown polarization labels"):
            fixed(zeros, ("RR", typo))
    for shape in ((), (2, obs.nrow)):
        with pytest.raises(ValueError, match="n_pol, n_row, n_frequency"):
            fixed(np.zeros(shape), ("RR", "LL")[: (shape or (1,))[0]])
    with pytest.raises(ValueError, match="two shapes"):
        clash = [jones("g", (2, n_ant, 1, 1)), jones("g", (2, 1, 1, n_freq))]
        DICalibration(obs, clash, sky)
    with pytest.raises(ValueError, match="n_pol 1 .* got 3"):
        jones("G", (3, n_ant, 1, 1))
    with pytest.raises(ValueError, match="n_frequency"):
        jones("G", (n_ant, 1, 1))
    with pytest.raises(ValueError, match="no feeds"):
        jones_axes(random_obs(("I", "Q", "U", "V")))
    imaging_only = generate_random_obs(
        obs.freq, 5, [-1, 1], [-1, 1], ju.polarization.PolarizationType(("RR", "LL"))
    )
    with pytest.raises(ValueError, match="antenna and time"):
        jones_axes(imaging_only)
