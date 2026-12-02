"""The configs of the registered calibration models.

Their builders are in `calibration/models.py`.
"""

from dataclasses import dataclass

from .....parse.models.distributions.distributions import (
    ProbabilityConfig,
    prior_config_factory,
)


@dataclass(frozen=True)
class ConstantConfig:
    """One value for all points.

    Parameters
    ----------
    prior: ProbabilityConfig
        The prior of the value, e.g. `[normal, 0.0, 0.05]`.
    """

    prior: ProbabilityConfig

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "ConstantConfig":
        return cls(prior=prior_config_factory(raw["prior"]))


@dataclass(frozen=True)
class WienerConfig:
    """A random walk from a normal start, on a regular grid of step `dt`.

    Parameters
    ----------
    dt: float
        The step of the grid, in the unit of the points (seconds for a gain).
    intercept: tuple[float, float]
        Mean and std of the value at the first point.
    deviations: tuple[float, float]
        Mean and std of the wander the walk accumulates from the first to the
        last point.
    """

    dt: float
    intercept: tuple[float, float]
    deviations: tuple[float, float]

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "WienerConfig":
        dt = float(raw["dt"])
        if dt <= 0:
            raise ValueError(f"wiener: `dt` must be positive, got {dt}")
        intercept, deviations = (
            tuple(float(v) for v in raw[key]) for key in ("intercept", "deviations")
        )
        if len(intercept) != 2 or len(deviations) != 2:
            raise ValueError("wiener: `intercept` and `deviations` are [mean, std]")
        return cls(dt, intercept, deviations)


@dataclass(frozen=True)
class PiecewiseConstantConfig:
    """One independent value per interval of length `dt`: a solution interval.

    The intervals start at the first point and are closed on the left. The
    value is constant within an interval and jumps at its edge; the values of
    different intervals are independent.

    Parameters
    ----------
    dt: float
        The length of an interval, in the unit of the points (seconds for a
        gain).
    prior: ProbabilityConfig
        The prior of every value, e.g. `[normal, 0.0, 1.0]`.
    """

    dt: float
    prior: ProbabilityConfig

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "PiecewiseConstantConfig":
        dt = float(raw["dt"])
        if dt <= 0:
            raise ValueError(f"piecewise_constant: `dt` must be positive, got {dt}")
        return cls(dt=dt, prior=prior_config_factory(raw["prior"]))


@dataclass(frozen=True)
class OrnsteinUhlenbeckConfig:
    """A stationary process that wanders around `mean` and forgets its past.

    The value at one point has the standard deviation `std` around `mean`.
    Two values a lag `t` apart have the correlation `exp(-t / correlation_time)`.
    In terms of a relaxation rate and a volatility: `rate = 1 / correlation_time`
    and `volatility = std * sqrt(2 / correlation_time)`.

    Parameters
    ----------
    mean: float
        The value the process returns to.
    std: float
        The standard deviation of the process at any one point.
    correlation_time: float
        The lag over which the correlation drops to 1/e, in the unit of the
        points (seconds for a gain).
    """

    mean: float
    std: float
    correlation_time: float

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "OrnsteinUhlenbeckConfig":
        mean, std, correlation_time = (
            float(raw[key]) for key in ("mean", "std", "correlation_time")
        )
        if std <= 0 or correlation_time <= 0:
            raise ValueError(
                "ornstein_uhlenbeck: `std` and `correlation_time` must be positive, "
                f"got {std} and {correlation_time}"
            )
        return cls(mean, std, correlation_time)
