"""The configs of the terms of `calibration`: one Jones matrix each.

A term has sections, e.g. `log_amplitude` and `phase` of the gain, and every
section names registered models, see `registry.py`. The builders of the terms
are in `calibration/terms/`.
"""

from dataclasses import dataclass

from .....parse.models.distributions.distributions import (
    ProbabilityConfig,
    prior_config_factory,
)
from .registry import ANTENNAS_KEY, MEAN_KEY, MODELS

REFERENCE_ANTENNA_KEY = "reference_antenna"
LOG_AMPLITUDE_KEY = "log_amplitude"
PHASE_KEY = "phase"
REFERENCE_FREQUENCY_KEY = "reference_frequency"
GAIN_KEY = "gain"
BANDPASS_KEY = "bandpass"
DELAY_KEY = "delay"
LEAKAGE_KEY = "leakage"
FEED_ROTATION_KEY = "feed_rotation"
PARALLACTIC_ANGLE_KEY = "parallactic_angle"
ELEVATION_KEY = "elevation"
RECEPTOR_ANGLE_KEY = "receptor_angle"
REAL_KEY = "real"
IMAG_KEY = "imag"
CONSTANT_KEY = "constant"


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

    ```yaml
    phase:                      # a section, here of the gain
      wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [10.0, 5.0]}
      constant: {prior: [normal, 0.0, 1.0]}
      antennas:                 # optional, replaces the models for single antennas
        7:                      # antenna id or name
          wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [30.0, 10.0]}
    log_amplitude:              # a section with a mean
      mean: [delta, 0.0]        # required: mean over antennas and the axis, per feed
      constant: {prior: [normal, 0.0, 0.05]}
    ```

    Every entry other than `antennas` and `mean` names a registered model, see
    `register_model`, and gives its parameters. The models add up: above, the
    phase is a Wiener process plus a constant. Every antenna and feed gets its
    own copy of every model, with its own latents. Antenna 7 above has a phase
    that wanders three times as far, and no constant. No model can be called
    `antennas` or `mean`.

    `mean` is there for what the data cannot see. A factor on the amplitudes
    of all antennas looks like a fainter sky, and a leakage that all antennas
    share looks like a polarized sky. A section of a log-amplitude or of a
    leakage therefore states its mean, one number per feed: `[delta, 0.0]`
    sets it, which fits a sky with a free flux; a prior such as
    `[normal, 0.0, 0.1]` learns it as one number, which fits data with a
    calibrator of known flux. The models then give the deviations from it.
    A phase or a delay has no `mean`: the same phase on all antennas cancels
    in every baseline, and the `reference_antenna` of the term fixes it.

    Parameters
    ----------
    models: dict[str, object]
        The model configs by model name. The models add up.
    antennas: dict[int | str, dict[str, object]]
        The model configs of the antennas that do not use `models`, by
        antenna id or name.
    mean: ProbabilityConfig | None
        The mean of the section over the antennas and its axis, one number
        per feed: set with `[delta, value]`, or learned with a prior such as
        `[normal, 0.0, 0.1]`. The models then give the deviations from it.
        None for a section without this entry: a phase or a delay, where the
        reference antenna fixes what the data cannot see.
    """

    models: dict
    antennas: dict
    mean: ProbabilityConfig | None = None

    @classmethod
    def from_yaml_dict(
        cls, raw: dict, where: str, has_mean: bool = False
    ) -> "AntennaModelsConfig":
        """Parse a section such as `calibration.gain.phase`.

        Parameters
        ----------
        raw: dict
            The section of the YAML.
        where: str
            The path of the section, for error messages.
        has_mean: bool
            Whether the section has the entry `mean`: an amplitude and a
            leakage have it, and have to state it.

        Raises
        ------
        ValueError
            If the section names a model that is not registered, a section
            with a mean does not state it, or another section states one.
        """
        raw = dict(raw)
        antennas = raw.pop(ANTENNAS_KEY, None) or {}
        if has_mean and MEAN_KEY not in raw:
            raise ValueError(
                f"{where} needs `{MEAN_KEY}`: the data cannot tell what all antennas "
                f"share from the sky. Set it, `[delta, 0.0]`, or learn it as one "
                f"number, e.g. `[normal, 0.0, 0.1]`"
            )
        if not has_mean and MEAN_KEY in raw:
            raise ValueError(
                f"{where} takes no `{MEAN_KEY}`, the reference antenna fixes it"
            )
        return cls(
            mean=prior_config_factory(raw.pop(MEAN_KEY)) if has_mean else None,
            models=_parse_models(raw, where),
            antennas={
                antenna: _parse_models(models, f"{where}.{ANTENNAS_KEY}.{antenna}")
                for antenna, models in antennas.items()
            },
        )


@dataclass(frozen=True)
class AmplitudePhaseConfig:
    """A term of the form `exp(log_amplitude + 1j * phase)`: the gain over time,
    the bandpass over frequency.

    A term without `log_amplitude` is phase-only, one without `phase`
    amplitude-only. One of the two is required.

    Parameters
    ----------
    log_amplitude: AntennaModelsConfig | None
        The models of the log-amplitude and its mean, None for a phase-only
        term.
    phase: AntennaModelsConfig | None
        The models of the phase in radians, None for an amplitude-only term.
    reference_antenna: int | str | None
        The id or the name of the antenna with zero phase. None fixes no
        antenna: the common phase of all antennas is then set by the priors
        alone.
    """

    log_amplitude: AntennaModelsConfig | None
    phase: AntennaModelsConfig | None
    reference_antenna: int | str | None

    KEY = None  # the key of the term in `calibration`, set by the subclasses

    @classmethod
    def from_yaml_dict(cls, raw: dict):
        """Parse the entry of the term in `calibration`.

        Raises
        ------
        ValueError
            If a key is unknown, or neither `log_amplitude` nor `phase` is given.
        """
        where = f"calibration.{cls.KEY}"
        known = {LOG_AMPLITUDE_KEY, PHASE_KEY, REFERENCE_ANTENNA_KEY}
        if set(raw) - known or not set(raw) & {LOG_AMPLITUDE_KEY, PHASE_KEY}:
            raise ValueError(
                f"{where} takes `{LOG_AMPLITUDE_KEY}` or `{PHASE_KEY}` or both, and "
                f"`{REFERENCE_ANTENNA_KEY}`, got {sorted(raw)}"
            )
        log_amplitude, phase = (
            None
            if raw.get(key) is None
            else AntennaModelsConfig.from_yaml_dict(
                raw[key], f"{where}.{key}", has_mean=key == LOG_AMPLITUDE_KEY
            )
            for key in (LOG_AMPLITUDE_KEY, PHASE_KEY)
        )
        return cls(log_amplitude, phase, raw.get(REFERENCE_ANTENNA_KEY))


class GainConfig(AmplitudePhaseConfig):
    """The `gain` entry of `calibration`: amplitude and phase over time.

    ```yaml
    gain:
      reference_antenna: 1      # antenna id or name, its phase is zero
      log_amplitude:            # optional, see `AntennaModelsConfig`
        mean: [delta, 0.0]
        ornstein_uhlenbeck: {mean: 0.0, std: 0.1, correlation_time: 600}
      phase:                    # optional, radians
        wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [10.0, 5.0]}
    ```
    """

    KEY = GAIN_KEY


class BandpassConfig(AmplitudePhaseConfig):
    """The `bandpass` entry of `calibration`: amplitude and phase over
    frequency, constant in time. A `dt` of a model is a width in Hz.

    ```yaml
    bandpass:
      reference_antenna: 1
      log_amplitude:
        mean: [delta, 0.0]      # next to a gain, the gain has the constant
        wiener: {dt: 2.0e6, intercept: [0.0, 0.1], deviations: [0.1, 0.05]}
    ```
    """

    KEY = BANDPASS_KEY


@dataclass(frozen=True)
class DelayConfig:
    """The `delay` entry of `calibration`: `exp(2j * pi * (nu - nu_ref) * tau)`.

    ```yaml
    delay:
      reference_antenna: 1      # antenna id or name, its delay is zero
      reference_frequency: 1.0e11   # Hz, optional, default: the mean of the frequencies
      delay:                    # tau in seconds, see `AntennaModelsConfig`
        constant: {prior: [normal, 0.0, 1.0e-9]}
    ```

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
class LeakageConfig:
    """The `leakage` entry of `calibration`: the signal of one feed in the
    other, a complex number `d` per antenna and feed that is constant.

    ```yaml
    leakage:                    # [[1, d_12], [d_21, 1]]
      mean: [delta, 0.0]        # required: the leakage all antennas share
      constant: {prior: [normal, 0.0, 0.05]}  # each antenna's own leakage
      antennas:                 # optional, replaces `constant` for single antennas
        7: {constant: {prior: [normal, 0.0, 0.2]}}
    ```

    `d` is built as `real + 1j * imag`, and the entries hold for both parts:
    each part of each antenna and feed gets its own latents, with the same
    prior. A leakage is a few percent and can be zero, where a phase has no
    meaning; in real and imaginary parts zero is an ordinary point, a normal
    prior on both is a circular complex Gaussian, and the cross hands are
    close to linear in them. Because `mean` holds for both parts, a set mean
    `[delta, m]` is `m + 1j * m`.

    The leakage has one value for all times and frequencies, so `constant` is
    its only model.

    The leakage mixes the feeds, so the response has to predict all four
    correlation products: `interferometry_response(..., full_coherency=True)`.

    Parameters
    ----------
    models: AntennaModelsConfig
        The `mean` over the antennas and the `constant` of each antenna, for
        the real and for the imaginary part of `d` alike.
    """

    models: AntennaModelsConfig

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "LeakageConfig":
        """Parse the `leakage` entry of `calibration`.

        Raises
        ------
        ValueError
            If `mean` is missing, or a model other than `constant` is named.
        """
        where = f"calibration.{LEAKAGE_KEY}"
        models = AntennaModelsConfig.from_yaml_dict(raw, where, has_mean=True)
        named = set(models.models).union(*models.antennas.values())
        if named - {CONSTANT_KEY}:
            raise ValueError(
                f"{where} takes the model `{CONSTANT_KEY}` only, got {sorted(named)}: "
                "the leakage has one value for all times and frequencies"
            )
        return cls(models)


@dataclass(frozen=True)
class FeedRotationConfig:
    """The `feed_rotation` entry of `calibration`: how the feeds of an antenna
    turn against the sky while it tracks a source.

    ```yaml
    feed_rotation:
      parallactic_angle: 1      # 1 and 0: alt-azimuth mounts
      elevation: 0
      receptor_angle: 0.0       # radians, optional
      antennas:                 # optional, the antennas that differ
        7: {parallactic_angle: 0}   # one equatorial mount
    ```

    The term has no models and no latents. It depends on the direction of the
    field, so it belongs to one observation and is built for each:
    `build_feed_rotation(config.feed_rotation, observation)`, appended to the
    list of `build_jones_matrices`.

    The angle of the feeds is

        psi = parallactic_angle * q + elevation * e + receptor_angle

    with the parallactic angle `q` and the elevation `e` of the source at the
    antenna. The coefficients say how the antenna is mounted:

    ==================  =================  =========
    mount               parallactic_angle  elevation
    ==================  =================  =========
    alt-azimuth         1                  0
    equatorial          0                  0
    Nasmyth, right arm  1                  1
    Nasmyth, left arm   1                  -1
    ==================  =================  =========

    Nothing is inferred from the names or the MOUNT column of the antennas.

    Parameters
    ----------
    parallactic_angle: float
        The coefficient of the parallactic angle.
    elevation: float
        The coefficient of the elevation.
    receptor_angle: float
        The angle of the feeds in the antenna in radians, 0 if not given.
    antennas: dict[int | str, dict[str, float]]
        The values of the antennas that differ, by antenna id or name, e.g.
        `{7: {"parallactic_angle": 0.0}}` for one equatorial mount.
    """

    parallactic_angle: float
    elevation: float
    receptor_angle: float
    antennas: dict

    @classmethod
    def from_yaml_dict(cls, raw: dict) -> "FeedRotationConfig":
        """Parse the `feed_rotation` entry of `calibration`.

        Raises
        ------
        ValueError
            If a key is unknown, or `parallactic_angle` or `elevation` is
            missing.
        """
        where = f"calibration.{FEED_ROTATION_KEY}"
        keys = {PARALLACTIC_ANGLE_KEY, ELEVATION_KEY, RECEPTOR_ANGLE_KEY}
        raw = dict(raw)
        antennas = raw.pop(ANTENNAS_KEY, None) or {}
        if set(raw) - keys or not {PARALLACTIC_ANGLE_KEY, ELEVATION_KEY} <= set(raw):
            raise ValueError(
                f"{where} takes `{PARALLACTIC_ANGLE_KEY}` and `{ELEVATION_KEY}`, e.g. "
                f"1 and 0 for an alt-azimuth mount, and optionally "
                f"`{RECEPTOR_ANGLE_KEY}` and `{ANTENNAS_KEY}`, got {sorted(raw)}"
            )
        for antenna, values in antennas.items():
            if set(values) - keys:
                raise ValueError(
                    f"{where}.{ANTENNAS_KEY}.{antenna} takes {sorted(keys)}, "
                    f"got {sorted(values)}"
                )
        return cls(
            parallactic_angle=float(raw[PARALLACTIC_ANGLE_KEY]),
            elevation=float(raw[ELEVATION_KEY]),
            receptor_angle=float(raw.get(RECEPTOR_ANGLE_KEY, 0.0)),
            antennas={
                antenna: {key: float(value) for key, value in values.items()}
                for antenna, values in antennas.items()
            },
        )


@dataclass(frozen=True)
class CalibrationConfig:
    """The `calibration` entry: one config per term, None for a term that is
    not there.

    ```yaml
    calibration:
      gain: ...                 # GainConfig
      bandpass: ...             # BandpassConfig
      delay: ...                # DelayConfig
      leakage: ...              # LeakageConfig
      feed_rotation: ...        # FeedRotationConfig
    ```

    The Jones matrix of an antenna is `J = G B K D P`: gain, bandpass, delay,
    leakage, feed rotation, whatever the order of the entries in the YAML. The
    feed rotation acts first on the signal.

    Parameters
    ----------
    gain: GainConfig | None
        Amplitude and phase over time.
    bandpass: BandpassConfig | None
        Amplitude and phase over frequency.
    delay: DelayConfig | None
        A phase slope over frequency.
    leakage: LeakageConfig | None
        The signal of one feed in the other.
    feed_rotation: FeedRotationConfig | None
        The turn of the feeds against the sky. It belongs to one observation
        and has no latents: `build_feed_rotation` builds it, not
        `build_jones_matrices`.
    """

    gain: GainConfig | None = None
    bandpass: BandpassConfig | None = None
    delay: DelayConfig | None = None
    leakage: LeakageConfig | None = None
    feed_rotation: FeedRotationConfig | None = None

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
        terms = {
            GAIN_KEY: GainConfig,
            BANDPASS_KEY: BandpassConfig,
            DELAY_KEY: DelayConfig,
            LEAKAGE_KEY: LeakageConfig,
            FEED_ROTATION_KEY: FeedRotationConfig,
        }
        if set(raw) - set(terms):
            raise ValueError(f"calibration knows the terms {sorted(terms)}, got {sorted(raw)}")
        return cls(**{
            key: config.from_yaml_dict(raw[key])
            for key, config in terms.items()
            if raw.get(key) is not None
        })  # fmt: skip
