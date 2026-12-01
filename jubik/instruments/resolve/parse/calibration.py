"""Parse `calibration`: the direction-independent effects of the antennas.

```yaml
calibration:
  gain:
    reference_antenna: 1            # antenna id or name, its phase is zero
    amplitude:                      # log-amplitude
      constant: {prior: [normal, 0.0, 0.05]}
    phase:                          # radians
      wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [10.0, 5.0]}
      constant: {prior: [normal, 0.0, 1.0]}
      antennas:
        7:
          wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [30.0, 10.0]}
```

The gain of an antenna and feed is `exp(amplitude + 1j * phase)`. A section
without `amplitude` gives a phase-only gain, one without `phase` an
amplitude-only gain.

Every entry of `amplitude` and `phase` names a registered model, see
`register_model`, and gives its parameters. The models of a section add up:
above, the phase is a Wiener process plus a constant. Every antenna and feed
gets its own copy of every model, with its own latents.

`antennas` replaces the models of the section for single antennas, by antenna
id or by name. Above, antenna 7 has a phase that wanders three times as far,
and no constant. The name `antennas` is reserved, no model can have it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from ....parse.models.distributions.distributions import (
    ProbabilityConfig,
    prior_config_factory,
)

ANTENNAS_KEY = "antennas"
REFERENCE_ANTENNA_KEY = "reference_antenna"
AMPLITUDE_KEY = "amplitude"
PHASE_KEY = "phase"
GAIN_KEY = "gain"

# name -> (config class, builder), see `register_model`
MODELS: dict[str, tuple[type, Callable]] = {}


def register_model(name: str, config: type):
    """Register a calibration model under `name`, as a decorator of its builder.

    A model gives the values of one real quantity (a phase, a log-amplitude)
    of one antenna and one feed along one axis: the time for a gain.

    The config is a dataclass of the parse layer, the builder is model code:

    >>> @dataclass(frozen=True)
    ... class RampConfig:
    ...     slope_std: float
    ...
    ...     @classmethod
    ...     def from_yaml_dict(cls, raw):
    ...         return cls(slope_std=float(raw["slope_std"]))

    >>> @register_model("ramp", RampConfig)
    ... def build_ramp(config, points, prefix):
    ...     domain = {prefix: jft.ShapeWithDtype(())}
    ...     return jft.Model(lambda x: config.slope_std * x[prefix] * points, domain=domain)

    `ramp: {slope_std: 1e-3}` in a section of the YAML then selects it. The
    module of the model has to be imported before the config is parsed.

    Parameters
    ----------
    name: str
        The key of the model in the YAML.
    config: type
        The config of the model, with a classmethod `from_yaml_dict(raw)` that
        parses the parameters under the key.

    The decorated builder `(config, points, prefix) -> jft.Model` returns the
    values at `points`, shape `(len(points),)`. `points` are the sorted times
    of the data in seconds after the first one. Every latent of the model has
    a name that starts with `prefix`.

    Raises
    ------
    ValueError
        If `name` is taken or reserved.
    """

    def register(build: Callable) -> Callable:
        if name in MODELS or name == ANTENNAS_KEY:
            raise ValueError(f"the calibration model name {name!r} is taken")
        MODELS[name] = (config, build)
        return build

    return register


# --------------------------------------------------------------------------------------
# Model configs, their builders are in `calibration/models.py`
# --------------------------------------------------------------------------------------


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


# --------------------------------------------------------------------------------------
# Term configs
# --------------------------------------------------------------------------------------


def _parse_models(raw: dict, where: str) -> dict:
    """The configs of the models `raw` names, by model name."""
    unknown = sorted(set(raw) - set(MODELS))
    if unknown:
        raise ValueError(
            f"{where}: unknown models {unknown}, registered are {sorted(MODELS)}"
        )
    return {name: MODELS[name][0].from_yaml_dict(params) for name, params in raw.items()}


@dataclass(frozen=True)
class QuantityConfig:
    """The models of one real quantity of a term, e.g. the phase of the gain.

    Parameters
    ----------
    models: dict[str, object]
        The model configs by model name. The models add up.
    antennas: dict[int | str, dict[str, object]]
        The model configs of the antennas that do not use `models`, by
        antenna id or name.
    """

    models: dict
    antennas: dict

    @classmethod
    def from_yaml_dict(cls, raw: dict, where: str) -> "QuantityConfig":
        """Parse a section such as `calibration.gain.phase`.

        Raises
        ------
        ValueError
            If the section names a model that is not registered.
        """
        raw = dict(raw)
        antennas = raw.pop(ANTENNAS_KEY, None) or {}
        return cls(
            models=_parse_models(raw, where),
            antennas={
                antenna: _parse_models(models, f"{where}.{ANTENNAS_KEY}.{antenna}")
                for antenna, models in antennas.items()
            },
        )


@dataclass(frozen=True)
class GainConfig:
    """The `gain` entry of `calibration`.

    Parameters
    ----------
    amplitude: QuantityConfig | None
        The models of the log-amplitude, None for a phase-only gain.
    phase: QuantityConfig | None
        The models of the phase in radians, None for an amplitude-only gain.
    reference_antenna: int | str | None
        The id or the name of the antenna with zero phase. None fixes no
        antenna: the common phase of all antennas is then set by the priors
        alone.
    """

    amplitude: QuantityConfig | None
    phase: QuantityConfig | None
    reference_antenna: int | str | None

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "GainConfig":
        """Parse the `gain` entry of `calibration`.

        Raises
        ------
        ValueError
            If a key is unknown, or neither `amplitude` nor `phase` is given.
        """
        where = f"calibration.{GAIN_KEY}"
        known = {AMPLITUDE_KEY, PHASE_KEY, REFERENCE_ANTENNA_KEY}
        if set(raw) - known or not set(raw) & {AMPLITUDE_KEY, PHASE_KEY}:
            raise ValueError(
                f"{where} takes `{AMPLITUDE_KEY}` or `{PHASE_KEY}` or both, and "
                f"`{REFERENCE_ANTENNA_KEY}`, got {sorted(raw)}"
            )
        amplitude, phase = (
            None
            if raw.get(key) is None
            else QuantityConfig.from_yaml_dict(raw[key], f"{where}.{key}")
            for key in (AMPLITUDE_KEY, PHASE_KEY)
        )
        return cls(amplitude, phase, raw.get(REFERENCE_ANTENNA_KEY))


@dataclass(frozen=True)
class CalibrationConfig:
    """The `calibration` entry: one config per term.

    Parameters
    ----------
    gain: GainConfig | None
        The gain, None for no gain.
    """

    gain: GainConfig | None

    @classmethod
    def from_yaml_dict(cls, raw: dict | None) -> "CalibrationConfig | None":
        """Parse the `calibration` entry; None means no calibration.

        Raises
        ------
        ValueError
            If a term is unknown.
        """
        if raw is None:
            return None
        if set(raw) - {GAIN_KEY}:
            raise ValueError(f"calibration knows the term `{GAIN_KEY}`, got {sorted(raw)}")
        gain = raw.get(GAIN_KEY)
        return cls(gain=None if gain is None else GainConfig.from_yaml_dict(gain))
