"""The registered calibration models: one real quantity along one axis.

A model gives the values of one quantity (a phase, a log-amplitude) of one
antenna and one feed at the points it is handed. It knows nothing of the
antennas, the feeds or the observation: the builder of the term, e.g.
`build_gain`, makes the copies and maps them to the data.

To add a model, write its config in `parse/calibration/models.py` and its builder
here, and register the builder with `register_model`.
"""

import jax
import jax.numpy as jnp
import nifty.re as jft
import numpy as np

from ....models.distributions import build_parametric_prior_from_prior_config
from ..parse.calibration import (
    ConstantConfig,
    IntegratedWienerConfig,
    OrnsteinUhlenbeckConfig,
    PiecewiseConstantConfig,
    WienerConfig,
    register_model,
)


@register_model("constant", ConstantConfig)
def build_constant(config: ConstantConfig, points: np.ndarray, prefix: str):
    value = build_parametric_prior_from_prior_config(
        prefix, config.prior, as_model=True
    )
    return jft.Model(
        lambda x: jnp.broadcast_to(value(x), points.shape),
        domain=value.domain,
        init=value.init,
    )


def _grid(points: np.ndarray, dt: float) -> tuple[float, np.ndarray]:
    """The span of `points` and a regular grid over it in steps of at most `dt`.

    The last point is the last knot, so the `deviations` of a walk hold there
    exactly. A single point at zero gets one step of `dt`.
    """
    span = float(points.max()) or dt
    n_steps = int(np.ceil(span / dt))
    return span, np.linspace(0.0, span, n_steps + 1)


@register_model("wiener", WienerConfig)
def build_wiener(config: WienerConfig, points: np.ndarray, prefix: str):
    span, grid = _grid(points, config.dt)
    # the wander over the span is sigma * sqrt(span)
    walk = jft.WienerProcess(
        x0=config.intercept,
        sigma=tuple(v / np.sqrt(span) for v in config.deviations),
        dt=grid[1],
        name=prefix,
        N_steps=len(grid) - 1,
    )
    return jft.Model(
        lambda x: jnp.interp(points, grid, walk(x)), domain=walk.domain, init=walk.init
    )


@register_model("integrated_wiener", IntegratedWienerConfig)
def build_integrated_wiener(
    config: IntegratedWienerConfig, points: np.ndarray, prefix: str
):
    span, grid = _grid(points, config.dt)
    # the value leaves its straight line by sigma * sqrt(span**3 / 3) over the span
    root_span = np.sqrt(span**3 / 3)
    start = tuple(np.array(v) for v in zip(config.intercept, config.slope))
    curve = jft.IntegratedWienerProcess(
        x0=start,  # (mean, std) of (value, slope)
        sigma=tuple(v / root_span for v in config.deviations),
        dt=grid[1],
        name=prefix,
        N_steps=len(grid) - 1,
    )
    return jft.Model(
        lambda x: jnp.interp(points, grid, curve(x)[:, 0]),
        domain=curve.domain,
        init=curve.init,
    )


@register_model("piecewise_constant", PiecewiseConstantConfig)
def build_piecewise_constant(
    config: PiecewiseConstantConfig, points: np.ndarray, prefix: str
):
    # the intervals without points get no latent
    intervals, interval_of_point = np.unique(
        np.floor(points / config.dt), return_inverse=True
    )
    values = build_parametric_prior_from_prior_config(
        prefix, config.prior, shape=intervals.shape, as_model=True
    )
    return jft.Model(
        lambda x: values(x)[interval_of_point], domain=values.domain, init=values.init
    )


@register_model("ornstein_uhlenbeck", OrnsteinUhlenbeckConfig)
def build_ornstein_uhlenbeck(
    config: OrnsteinUhlenbeckConfig, points: np.ndarray, prefix: str
):
    # exact at the points, however far apart: the deviation from the mean
    # decays by `decay` from one point to the next and gains `kick * xi`
    decay = np.exp(-np.diff(points, prepend=points[0]) / config.correlation_time)
    kick = config.std * np.sqrt(1.0 - decay**2)
    decay[0], kick[0] = 0.0, config.std  # the first point starts stationary

    def chain(first, second):  # two steps in a row are one step
        return second[0] * first[0], second[0] * first[1] + second[1]

    def process(x):
        _, deviation = jax.lax.associative_scan(chain, (decay, kick * x[prefix]))
        return config.mean + deviation

    return jft.Model(process, domain={prefix: jft.ShapeWithDtype(points.shape)})
