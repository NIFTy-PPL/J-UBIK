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

The other terms are built the same way from sections of models:

```yaml
calibration:
  bandpass:                         # exp(amplitude + 1j * phase) over frequency
    reference_antenna: 1
    amplitude:
      wiener: {dt: 2.0e6, intercept: [0.0, 0.1], deviations: [0.1, 0.05]}  # dt in Hz
  delay:                            # exp(2j * pi * (nu - nu_ref) * tau)
    reference_antenna: 1
    reference_frequency: 1.0e11     # Hz, default: the mean of the frequencies
    delay:                          # tau in seconds
      constant: {prior: [normal, 0.0, 1.0e-9]}
```

The Jones matrix of an antenna is the product gain, bandpass, delay, whatever
the order of the entries in the YAML.

The built-in models, see `models.py` for their parameters:

- `constant`: one value.
- `piecewise_constant`: one independent value per interval `dt`, a solution
  interval.
- `wiener`: a random walk, neighbouring times are tied together.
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
    OrnsteinUhlenbeckConfig,
    PiecewiseConstantConfig,
    WienerConfig,
)
from .registry import ANTENNAS_KEY, MODELS, register_model
from .terms import (
    AMPLITUDE_KEY,
    BANDPASS_KEY,
    DELAY_KEY,
    GAIN_KEY,
    PHASE_KEY,
    REFERENCE_ANTENNA_KEY,
    REFERENCE_FREQUENCY_KEY,
    AmplitudePhaseConfig,
    AntennaModelsConfig,
    BandpassConfig,
    CalibrationConfig,
    DelayConfig,
    GainConfig,
)
