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

    ```yaml
    constant:
      prior: [normal, 0.0, 0.05]  # the value, any prior of jubik
    ```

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
    """A random walk from a normal start, on a regular grid of steps of at most `dt`.

    ```yaml
    wiener:
      dt: 30                    # largest grid step, in the unit of the axis (s for a gain)
      intercept: [0.0, 1.0]     # value at the first point: mean, std
      deviations: [0.5, 0.2]    # wander from the first to the last point: mean, std
    ```

    Parameters
    ----------
    dt: float
        The largest step of the grid, in the unit of the points (seconds for a
        gain). The grid runs from the first to the last point in equal steps.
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
class IntegratedWienerConfig:
    """A smooth curve whose slope is a random walk, on a regular grid of steps
    of at most `dt`.

    ```yaml
    integrated_wiener:
      dt: 30                    # largest grid step, in the unit of the axis (s for a gain)
      intercept: [0.0, 1.0]     # value at the first point: mean, std
      slope: [0.0, 1.0e-3]      # rate at the first point, per axis unit: mean, std
      deviations: [0.5, 0.2]    # off that straight line over the span: mean, std
    ```

    The value starts at `intercept` with the slope `slope` and leaves the
    straight line through them by the `deviations` over the span of the
    points. A phase with a drifting rate is an example.

    Parameters
    ----------
    dt: float
        The largest step of the grid, in the unit of the points (seconds for a
        gain). The grid runs from the first to the last point in equal steps.
    intercept: tuple[float, float]
        Mean and std of the value at the first point.
    slope: tuple[float, float]
        Mean and std of the slope at the first point, per unit of the points
        (radians per second for the phase of a gain).
    deviations: tuple[float, float]
        Mean and std of how far the curve leaves the straight line of
        `intercept` and `slope` from the first to the last point.
    """

    dt: float
    intercept: tuple[float, float]
    slope: tuple[float, float]
    deviations: tuple[float, float]

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "IntegratedWienerConfig":
        dt = float(raw["dt"])
        if dt <= 0:
            raise ValueError(f"integrated_wiener: `dt` must be positive, got {dt}")
        intercept, slope, deviations = (
            tuple(float(v) for v in raw[key])
            for key in ("intercept", "slope", "deviations")
        )
        if not len(intercept) == len(slope) == len(deviations) == 2:
            raise ValueError(
                "integrated_wiener: `intercept`, `slope` and `deviations` are [mean, std]"
            )
        return cls(dt, intercept, slope, deviations)


@dataclass(frozen=True)
class PiecewiseConstantConfig:
    """One independent value per interval of length `every`: a solution interval.

    ```yaml
    piecewise_constant:
      every: 60                 # interval length, in the unit of the axis (s for a gain)
      prior: [normal, 0.0, 1.0] # every value, independently
    ```

    The axis is cut into intervals of length `every`, counted from its first
    point: `[0, every)`, `[every, 2 every)`, ... For a term shared by several
    observations that is the first point of all of them. The value is constant
    within an interval and jumps at its edge; the values of different intervals
    are independent. An interval without points gets no value.

    Parameters
    ----------
    every: float
        The length of an interval, in the unit of the points (seconds for a
        gain, Hz for a bandpass).
    prior: ProbabilityConfig
        The prior of every value, e.g. `[normal, 0.0, 1.0]`.
    """

    every: float
    prior: ProbabilityConfig

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "PiecewiseConstantConfig":
        every = float(raw["every"])
        if every <= 0:
            raise ValueError(f"piecewise_constant: `every` must be positive, got {every}")
        return cls(every=every, prior=prior_config_factory(raw["prior"]))


@dataclass(frozen=True)
class OrnsteinUhlenbeckConfig:
    """A stationary process that wanders around `mean` and forgets its past.

    ```yaml
    ornstein_uhlenbeck:
      mean: 0.0                 # the value it returns to
      std: 0.1                  # its scatter at any one point
      correlation_time: 600     # lag of correlation 1/e, in the unit of the axis
    ```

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
