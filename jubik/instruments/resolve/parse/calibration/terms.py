"""The configs of the terms of `calibration`: one Jones matrix each.

A term has sections, e.g. `amplitude` and `phase` of the gain, and every
section names registered models, see `registry.py`. The builders of the terms
are in `calibration/terms/`.
"""

from dataclasses import dataclass

from .registry import ANTENNAS_KEY, MODELS

REFERENCE_ANTENNA_KEY = "reference_antenna"
AMPLITUDE_KEY = "amplitude"
PHASE_KEY = "phase"
GAIN_KEY = "gain"


def _parse_models(raw: dict, where: str) -> dict:
    """The configs of the models `raw` names, by model name."""
    unknown = sorted(set(raw) - set(MODELS))
    if unknown:
        raise ValueError(
            f"{where}: unknown models {unknown}, registered are {sorted(MODELS)}"
        )
    return {name: MODELS[name][0].from_yaml_dict(params) for name, params in raw.items()}


@dataclass(frozen=True)
class AntennaModelsConfig:
    """The models of one section of a term, e.g. the phase of the gain.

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
    def from_yaml_dict(cls, raw: dict, where: str) -> "AntennaModelsConfig":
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
    amplitude: AntennaModelsConfig | None
        The models of the log-amplitude, None for a phase-only gain.
    phase: AntennaModelsConfig | None
        The models of the phase in radians, None for an amplitude-only gain.
    reference_antenna: int | str | None
        The id or the name of the antenna with zero phase. None fixes no
        antenna: the common phase of all antennas is then set by the priors
        alone.
    """

    amplitude: AntennaModelsConfig | None
    phase: AntennaModelsConfig | None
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
            else AntennaModelsConfig.from_yaml_dict(raw[key], f"{where}.{key}")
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
