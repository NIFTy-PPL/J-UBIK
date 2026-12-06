import numpy as np
import pytest

pytest.importorskip("jax_finufft")

from jubik.instruments.jwst.rotation_and_shift.linear_rotation_and_shift import (
    build_linear_rotation_and_shift,
)
from jubik.instruments.jwst.rotation_and_shift.nufft_rotation_and_shift import (
    build_nufft_rotation_and_shift,
)


def _box_field(maxy, maxx):
    field = np.zeros((maxy, maxx))
    field[40:60, 40:60] = 1.0
    return field


def _gaussian_field(maxy, maxx, sigma=16.0):
    yy, xx = np.mgrid[:maxy, :maxx]
    return np.exp(
        -(((yy - maxy / 2) ** 2 + (xx - maxx / 2) ** 2) / (2 * sigma**2))
    )


def _grid_yx(maxy, maxx):
    return np.array(
        np.meshgrid(np.arange(maxy), np.arange(maxx), indexing="ij"),
        dtype=float,
    )


def test_identity_square():
    field = _box_field(128, 128)
    centers_yx = _grid_yx(*field.shape)
    rs = build_nufft_rotation_and_shift(field.shape, field.shape)
    assert np.allclose(rs(field, centers_yx), field, atol=1e-5)


def test_identity_nonsquare():
    field = _box_field(128, 160)
    centers_yx = _grid_yx(*field.shape)
    rs = build_nufft_rotation_and_shift(field.shape, field.shape)
    assert np.allclose(rs(field, centers_yx), field, atol=1e-5)


def test_agreement_with_linear_on_smooth_field():
    # Cross-validates the two independent interpolation implementations on a
    # sub-pixel shift. The tolerance is set by the bilinear interpolation
    # error (~1/sigma^2); the NUFFT is spectrally accurate.
    field = _gaussian_field(128, 160)
    centers_yx = _grid_yx(*field.shape) + 3.3

    lin = build_linear_rotation_and_shift(
        out_shape=field.shape, order=1
    )(field, centers_yx)
    nft = build_nufft_rotation_and_shift(
        field.shape, field.shape
    )(field, centers_yx)

    interior = np.s_[8:-8, 8:-8]
    assert np.allclose(lin[interior], nft[interior], atol=2e-3)


def test_constant_mode_zeroes_out_of_range():
    # The mask in mode="constant" is strict (> 2pi), so shift by a non-integer
    # to keep coordinates off the exact grid boundary, where they would wrap.
    field = _gaussian_field(128, 160)
    centers_yx = _grid_yx(*field.shape)
    centers_yx[0] += 100.5

    rs = build_nufft_rotation_and_shift(
        field.shape, field.shape, mode="constant"
    )
    out = np.array(rs(field, centers_yx))

    out_of_range = centers_yx[0] > field.shape[0]
    assert np.all(out[out_of_range] == 0.0)


def test_invalid_mode_raises():
    field = _gaussian_field(128, 160)
    centers_yx = _grid_yx(*field.shape)
    rs = build_nufft_rotation_and_shift(
        field.shape, field.shape, mode="mirror"
    )
    with pytest.raises(ValueError, match="wrap.*constant"):
        rs(field, centers_yx)


@pytest.mark.parametrize(
    "builder",
    [
        lambda shape: build_linear_rotation_and_shift(out_shape=shape),
        lambda shape: build_nufft_rotation_and_shift(shape, shape),
    ],
    ids=["linear", "nufft"],
)
def test_mismatched_coordinate_shape_raises(builder):
    field = _gaussian_field(32, 48)
    transposed_centers_yx = _grid_yx(48, 32)

    with pytest.raises(
        ValueError,
        match=r"trailing shape \(48, 32\) does not match out_shape \(32, 48\)",
    ):
        builder(field.shape)(field, transposed_centers_yx)


def _fourier_reference(field, centers_yx):
    # Direct trigonometric-interpolation sum, independent of FINUFFT.
    ky, kx = (np.fft.fftfreq(n) for n in field.shape)
    coeffs = np.fft.ifft2(field)
    phase_y = np.exp(-2j * np.pi * np.multiply.outer(centers_yx[0], ky))
    phase_x = np.exp(-2j * np.pi * np.multiply.outer(centers_yx[1], kx))
    return np.einsum("...a,...b,ab->...", phase_y, phase_x, coeffs).real


SHAPES = [(8, 8), (9, 9), (8, 9), (9, 8), (16, 21)]


@pytest.mark.parametrize("shape", SHAPES, ids=str)
@pytest.mark.parametrize("kind", ["constant", "random"])
def test_identity_parity(shape, kind):
    rng = np.random.default_rng(42)
    field = np.ones(shape) if kind == "constant" else rng.normal(size=shape)
    rs = build_nufft_rotation_and_shift(shape, shape)
    out = np.asarray(rs(field, _grid_yx(*shape)))
    np.testing.assert_allclose(out, field, atol=1e-4)


@pytest.mark.parametrize("shape", [(9, 9), (9, 12), (12, 9)], ids=str)
def test_noninteger_shift_matches_fourier_reference(shape):
    field = np.random.default_rng(0).normal(size=shape)
    centers_yx = _grid_yx(*shape) + np.array([0.37, -1.6])[:, None, None]
    rs = build_nufft_rotation_and_shift(shape, shape, mode="wrap")
    np.testing.assert_allclose(
        rs(field, centers_yx), _fourier_reference(field, centers_yx), atol=1e-4
    )


def test_nonsquare_out_shape_matches_linear_and_reference():
    # sky_shape != out_shape, both non-square: output is out_shape in yx
    # order (like the linear path) and values follow the yx coordinates.
    sky_shape, out_shape = (12, 9), (5, 7)
    field = np.random.default_rng(1).normal(size=sky_shape)
    centers_yx = 0.5 + np.stack(
        [
            np.broadcast_to(1.3 * np.arange(5)[:, None], out_shape),
            np.broadcast_to(0.9 * np.arange(7)[None, :], out_shape),
        ]
    )
    nft = np.asarray(
        build_nufft_rotation_and_shift(sky_shape, out_shape)(field, centers_yx)
    )
    lin = build_linear_rotation_and_shift(out_shape)(field, centers_yx)
    assert nft.shape == lin.shape == out_shape
    np.testing.assert_allclose(
        nft, _fourier_reference(field, centers_yx), atol=1e-4
    )


def _stacked_centers(out_shape, n_exposures=3):
    # Rotated, shifted exposures; the last one runs past the sky edge so
    # mode="constant" masks part of it.
    rng = np.random.default_rng(3)
    base = _grid_yx(*out_shape) * 0.7 + 1.1
    centers = []
    for i in range(n_exposures):
        theta = rng.uniform(-0.3, 0.3)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])
        centers.append(np.einsum("ij,j...->i...", rot, base) + 4.0 * i)
    return np.stack(centers, axis=1)  # (2, n, ny, nx)


@pytest.mark.parametrize("algorithm", ["linear", "nufft"])
def test_stacked_exposures_one_call_matches_per_exposure(algorithm):
    import jax

    from jubik.instruments.jwst.parse.rotation_and_shift.rotation_and_shift import (
        LinearConfig,
        NufftConfig,
    )
    from jubik.instruments.jwst.rotation_and_shift.coordinates_correction import (
        Coordinates,
    )
    from jubik.instruments.jwst.rotation_and_shift.rotation_and_shift import (
        build_rotation_and_shift,
    )

    sky_shape, out_shape = (24, 20), (13, 17)
    field = np.random.default_rng(4).normal(size=sky_shape)
    centers = _stacked_centers(out_shape)
    # masking exercised
    assert np.any(centers > np.array(sky_shape)[:, None, None, None])

    one_call = build_rotation_and_shift(
        {"sky": jax.ShapeDtypeStruct(sky_shape, field.dtype)},
        Coordinates(centers),
        {"linear": LinearConfig(), "nufft": NufftConfig()}[algorithm],
    )
    rs = one_call.rotation_and_shift_algorithm
    per_exposure = lambda f, c: jax.numpy.stack(
        [rs(f, c[:, i]) for i in range(c.shape[1])]
    )

    np.testing.assert_allclose(
        one_call({"sky": field}), per_exposure(field, centers), rtol=0, atol=1e-12
    )

    cotangent = np.random.default_rng(5).normal(size=centers.shape[1:])
    _, vjp_one = jax.vjp(rs, field, centers)
    _, vjp_per = jax.vjp(per_exposure, field, centers)
    for g_one, g_per in zip(vjp_one(cotangent), vjp_per(cotangent)):
        np.testing.assert_allclose(g_one, g_per, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "shape", [(13, 17), (3, 13, 17), (3, 2, 13, 17), (1, 2, 2, 13, 17)], ids=str
)
def test_bad_coordinate_shape_raises_value_error(shape):
    import jax

    from jubik.instruments.jwst.parse.rotation_and_shift.rotation_and_shift import (
        LinearConfig,
    )
    from jubik.instruments.jwst.rotation_and_shift.coordinates_correction import (
        Coordinates,
    )
    from jubik.instruments.jwst.rotation_and_shift.rotation_and_shift import (
        build_rotation_and_shift,
    )

    with pytest.raises(ValueError, match="Unexpected"):
        build_rotation_and_shift(
            {"sky": jax.ShapeDtypeStruct((24, 20), float)},
            Coordinates(np.zeros(shape)),
            LinearConfig(),
        )


@pytest.mark.parametrize(
    "upsampfac, factors", [(None, {"1.25", "2.0"}), (0, {"0.0"}), (3, {"3.0"})]
)
def test_upsampfac_from_the_config_reaches_finufft(upsampfac, factors):
    import re

    import jax

    from jubik.instruments.jwst.parse.rotation_and_shift.rotation_and_shift import (
        rotation_and_shift_algorithm_config_factory,
    )
    from jubik.instruments.jwst.rotation_and_shift.coordinates_correction import (
        Coordinates,
    )
    from jubik.instruments.jwst.rotation_and_shift.rotation_and_shift import (
        build_rotation_and_shift,
    )

    settings = {} if upsampfac is None else {"upsampfac": upsampfac}
    config = rotation_and_shift_algorithm_config_factory({"nufft": settings})
    assert config.upsampfac == (None if upsampfac is None else float(upsampfac))

    sky_shape, out_shape = (24, 20), (13, 17)
    centers = _stacked_centers(out_shape)
    sky = jax.ShapeDtypeStruct(sky_shape, np.float64)
    rs = build_rotation_and_shift({"sky": sky}, Coordinates(centers), config)
    jaxpr = str(jax.make_jaxpr(rs)({"sky": np.zeros(sky_shape)}))
    assert set(re.findall(r"upsampfac=([\d.]+)", jaxpr)) == factors
