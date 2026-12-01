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
REFERENCE_FREQUENCY_KEY = "reference_frequency"
GAIN_KEY = "gain"
BANDPASS_KEY = "bandpass"
DELAY_KEY = "delay"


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
class AmplitudePhaseConfig:
    """A term of the form `exp(amplitude + 1j * phase)`: the gain over time,
    the bandpass over frequency.

    Parameters
    ----------
    amplitude: AntennaModelsConfig | None
        The models of the log-amplitude, None for a phase-only term.
    phase: AntennaModelsConfig | None
        The models of the phase in radians, None for an amplitude-only term.
    reference_antenna: int | str | None
        The id or the name of the antenna with zero phase. None fixes no
        antenna: the common phase of all antennas is then set by the priors
        alone.
    """

    amplitude: AntennaModelsConfig | None
    phase: AntennaModelsConfig | None
    reference_antenna: int | str | None

    KEY = None  # the key of the term in `calibration`, set by the subclasses

    @classmethod
    def from_yaml_dict(cls, raw: dict):
        """Parse the entry of the term in `calibration`.

        Raises
        ------
        ValueError
            If a key is unknown, or neither `amplitude` nor `phase` is given.
        """
        where = f"calibration.{cls.KEY}"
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


class GainConfig(AmplitudePhaseConfig):
    """The `gain` entry of `calibration`: amplitude and phase over time."""

    KEY = GAIN_KEY


class BandpassConfig(AmplitudePhaseConfig):
    """The `bandpass` entry of `calibration`: amplitude and phase over
    frequency. A `dt` of a model is a width in Hz."""

    KEY = BANDPASS_KEY


@dataclass(frozen=True)
class DelayConfig:
    """The `delay` entry of `calibration`.

    Parameters
    ----------
    delay: AntennaModelsConfig
        The models of the delay `tau` in seconds, one value per antenna and
        feed.
    reference_antenna: int | str | None
        The id or the name of the antenna with zero delay. None fixes no
        antenna.
    reference_frequency: float | None
        The frequency in Hz at which the phase of the delay is zero. None
        takes the mean of the frequencies of the data.
    """

    delay: AntennaModelsConfig
    reference_antenna: int | str | None
    reference_frequency: float | None

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "DelayConfig":
        """Parse the `delay` entry of `calibration`.

        Raises
        ------
        ValueError
            If a key is unknown or `delay` is missing.
        """
        where = f"calibration.{DELAY_KEY}"
        known = {DELAY_KEY, REFERENCE_ANTENNA_KEY, REFERENCE_FREQUENCY_KEY}
        if set(raw) - known or raw.get(DELAY_KEY) is None:
            raise ValueError(
                f"{where} takes `{DELAY_KEY}`, `{REFERENCE_ANTENNA_KEY}` and "
                f"`{REFERENCE_FREQUENCY_KEY}`, got {sorted(raw)}"
            )
        reference_frequency = raw.get(REFERENCE_FREQUENCY_KEY)
        return cls(
            delay=AntennaModelsConfig.from_yaml_dict(raw[DELAY_KEY], f"{where}.{DELAY_KEY}"),
            reference_antenna=raw.get(REFERENCE_ANTENNA_KEY),
            reference_frequency=(
                None if reference_frequency is None else float(reference_frequency)
            ),
        )


@dataclass(frozen=True)
class CalibrationConfig:
    """The `calibration` entry: one config per term, None for a term that is
    not there.

    Parameters
    ----------
    gain: GainConfig | None
        Amplitude and phase over time.
    bandpass: BandpassConfig | None
        Amplitude and phase over frequency.
    delay: DelayConfig | None
        A phase slope over frequency.
    """

    gain: GainConfig | None = None
    bandpass: BandpassConfig | None = None
    delay: DelayConfig | None = None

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
        terms = {GAIN_KEY: GainConfig, BANDPASS_KEY: BandpassConfig, DELAY_KEY: DelayConfig}
        if set(raw) - set(terms):
            raise ValueError(f"calibration knows the terms {sorted(terms)}, got {sorted(raw)}")
        return cls(**{
            key: config.from_yaml_dict(raw[key])
            for key, config in terms.items()
            if raw.get(key) is not None
        })  # fmt: skip
