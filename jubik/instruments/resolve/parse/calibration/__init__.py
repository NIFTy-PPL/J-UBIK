"""Parse `calibration`: the direction-independent effects of the antennas.

```yaml
calibration:
  gain:
    reference_antenna: 1            # antenna id or name, its phase is zero
    log_amplitude:
      mean: [delta, 0.0]            # its mean over antennas and times
      ornstein_uhlenbeck: {mean: 0.0, std: 0.1, correlation_time: 600}
    phase:                          # radians
      wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [10.0, 5.0]}
      constant: {prior: [normal, 0.0, 1.0]}
      antennas:
        7:
          wiener: {dt: 30, intercept: [0.0, 1.0], deviations: [30.0, 10.0]}
  bandpass:
    reference_antenna: 1
    log_amplitude:
      mean: [delta, 0.0]
      wiener: {dt: 2.0e6, intercept: [0.0, 0.1], deviations: [0.1, 0.05]}  # dt in Hz
  delay:
    reference_antenna: 1
    delay:                          # tau in seconds
      constant: {prior: [normal, 0.0, 1.0e-9]}
  leakage:
    real:
      mean: [delta, 0.0]
      constant: {prior: [normal, 0.0, 0.05]}
    imag:
      mean: [delta, 0.0]
      constant: {prior: [normal, 0.0, 0.05]}
  feed_rotation:
    parallactic_angle: 1            # 1 and 0: alt-azimuth mounts
    elevation: 0
```

A term is one Jones matrix with its own physics. Its keys are documented in
its config class, with a YAML block: `GainConfig`, `BandpassConfig`,
`DelayConfig`, `LeakageConfig`, `FeedRotationConfig`; their order in the
matrix product in `CalibrationConfig`. A section of a term, such as the
`phase` of the gain, is a sum of models plus the entries `antennas` and
`mean`, see `AntennaModelsConfig`.

The built-in models, each documented in its config class in `models.py`:

- `constant`: one value.
- `piecewise_constant`: one independent value per interval `every`, a solution
  interval.
- `wiener`: a random walk, neighbouring times are tied together.
- `integrated_wiener`: a smooth curve whose slope is a random walk, e.g. a
  phase with a drifting rate.
- `ornstein_uhlenbeck`: wanders around a mean with a correlation time, exact
  on uneven times.

The files follow the two axes of the config:

- `registry.py`: `register_model`, the models a section can name.
- `models.py`: the configs of the models, e.g. `WienerConfig`.
- `terms.py`: the configs of the terms, e.g. `GainConfig`, and
  `CalibrationConfig`.
"""

from .models import (
    ConstantConfig,
    IntegratedWienerConfig,
    OrnsteinUhlenbeckConfig,
    PiecewiseConstantConfig,
    WienerConfig,
)
from .registry import ANTENNAS_KEY, MEAN_KEY, MODELS, register_model
from .terms import (
    BANDPASS_KEY,
    DELAY_KEY,
    ELEVATION_KEY,
    FEED_ROTATION_KEY,
    GAIN_KEY,
    IMAG_KEY,
    LEAKAGE_KEY,
    LOG_AMPLITUDE_KEY,
    PARALLACTIC_ANGLE_KEY,
    PHASE_KEY,
    REAL_KEY,
    RECEPTOR_ANGLE_KEY,
    REFERENCE_ANTENNA_KEY,
    REFERENCE_FREQUENCY_KEY,
    AmplitudePhaseConfig,
    AntennaModelsConfig,
    BandpassConfig,
    CalibrationConfig,
    DelayConfig,
    FeedRotationConfig,
    GainConfig,
    LeakageConfig,
)
