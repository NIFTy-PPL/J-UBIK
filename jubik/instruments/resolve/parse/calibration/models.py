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

