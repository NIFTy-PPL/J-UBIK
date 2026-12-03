"""`nonlinear_minimizer_jit`: the parser's nonlinear-update kwargs, and NIFTy's
nonlinear sample update run with them."""

import logging

import jax
import jax.numpy as jnp
import nifty.re as jft
import numpy as np
import pytest

from jubik.minimization_parser import MinimizationParser

jax.config.update("jax_enable_x64", True)


def _config(jit=None):
    config = {
        "samples": {
            "switches": [0],
            "n_samples": [2],
            "mode": ["nonlinear_resample"],
            "lin_maxiter": [100],
            "nonlin_xtol": [1e-7],
            "nonlin_maxiter": [20],
            "nonlin_cg_maxiter": [40],
        },
        "kl_minimization": {"switches": [0], "kl_maxiter": [1], "kl_absdelta": [1.0]},
        "n_total_iterations": 1,
        "delta": {"switches": [0], "values": [1e-6]},
    }
    if jit is not None:
        config["nonlinear_minimizer_jit"] = jit
    return config


def _parser(jit=None):
    return MinimizationParser(_config(jit), n_dof=10, verbose=False)


def test_off_gives_todays_kwargs():
    for parser in (_parser(), _parser(jit=False)):
        assert parser.nonlinear_minimizer_jit is False
        assert parser.nonlinearly_update_kwargs(0) == dict(
            minimize_kwargs=dict(
                name="nonlin sampling",
                xtol=1e-7,
                miniter=None,
                maxiter=20,
                cg_kwargs=dict(
                    name="nonlin_cg",
                    absdelta=None,
                    tol=None,
                    atol=None,
                    miniter=None,
                    maxiter=40,
                ),
            )
        )


def test_on_takes_static_newton_cg_and_an_unnamed_inner_cg():
    off = _parser().nonlinearly_update_kwargs(0)
    parser = _parser(jit=True)
    on = parser.nonlinearly_update_kwargs(0)
    assert parser.nonlinear_minimizer_jit is True
    assert set(on) == {"minimize", "minimize_kwargs"}
    assert on["minimize"] is jft.optimize._static_newton_cg
    off["minimize_kwargs"]["cg_kwargs"]["name"] = None
    assert on["minimize_kwargs"] == off["minimize_kwargs"]


@pytest.mark.parametrize("value", ["yes", 1, 0.0])
def test_non_boolean_is_refused(value):
    with pytest.raises(ValueError, match="nonlinear_minimizer_jit"):
        _parser(jit=value)


_DOMAIN = {"a": jft.ShapeWithDtype((64,), float)}


def _likelihood():
    """A Gaussian likelihood of a log-normal signal: nonlinear, so each update
    takes several Newton steps, each with its own inner CG. Well conditioned,
    so rounding cannot move a stop (CG amplifies it on stiff problems)."""
    model = jft.Model(
        lambda p: jnp.exp(0.3 * (p["a"] + jnp.roll(p["a"], 1))), domain=_DOMAIN
    )
    truth = jft.random_like(jax.random.PRNGKey(1), model.domain)
    noise = 0.5 * jax.random.normal(jax.random.PRNGKey(2), model.target.shape)
    data = model(truth) + noise
    return jft.Gaussian(data, noise_cov_inv=lambda r: r / 0.5**2).amend(model)


def _vi(likelihood, parser):
    # optimize_kl's jit flags, from the parser (OptimizeVI's defaults differ)
    flags = ("linear_minimizer_jit", "nonlinear_minimizer_jit")
    return jft.OptimizeVI(
        likelihood, 1, **{k: parser.optimize_kl_kwargs[k] for k in flags}
    )


def _update(vi, parser, seed):
    """Nonlinearly updated samples as optimize_kl makes them with this
    parser's settings, from linear samples drawn without the jit."""
    position = jft.Vector(jft.random_like(jax.random.PRNGKey(seed), _DOMAIN))
    keys = jax.random.split(jax.random.PRNGKey(seed + 100), 2)
    linear, _ = vi.draw_linear_samples(position, keys, **parser.draw_linear_kwargs(0))
    kwargs = parser.nonlinearly_update_kwargs(0)  # anew each time, as optimize_kl
    return jax.block_until_ready(
        vi.nonlinearly_update_samples(linear, point_estimates=(), **kwargs)
    )


def _flat(tree):
    return np.concatenate([np.ravel(v) for v in jax.tree.leaves(tree)])


def test_on_updates_to_todays_samples():
    likelihood = _likelihood()
    (today, today_states), (jitted, jitted_states) = (
        _update(_vi(likelihood, parser), parser, seed=4)
        for parser in (_parser(), _parser(jit=True))
    )
    # every sample stopped on the parser's xtol, after the same Newton steps
    assert np.all(today_states.status == 0) and np.all(today_states.nit >= 3)
    np.testing.assert_array_equal(jitted_states.status, today_states.status)
    np.testing.assert_array_equal(jitted_states.nit, today_states.nit)
    # and the samples are the same, to rounding
    today, jitted = _flat(today.samples), _flat(jitted.samples)
    assert np.max(np.abs(jitted - today)) <= 1e-9 * np.max(np.abs(today))


def test_on_compiles_the_update_once(caplog):
    # a second update (new key, new position, as in each KL iteration)
    # compiles nothing
    parser = _parser(jit=True)
    vi = _vi(_likelihood(), parser)
    _update(vi, parser, seed=0)
    # the jax logger's own level, so a JAX_LOGGING_LEVEL above WARNING cannot
    # silence the compile records
    with caplog.at_level(logging.WARNING, logger="jax"), jax.log_compiles(True):
        _update(vi, parser, seed=1)
    compiles = [r.getMessage() for r in caplog.records if "Compiling" in r.getMessage()]
    assert compiles == []
