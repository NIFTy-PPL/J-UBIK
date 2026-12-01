"""Parse `calibration`: the direction-independent effects of the antennas.

```yaml
calibration:
  gain:
    reference_antenna: 1            # antenna id or name, its phase is zero
    amplitude:                      # log-amplitude
      mean: [delta, 0.0]            # its mean over antennas and times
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
and no constant.

The data cannot see everything, and the config states what is done about it:

- The same phase on all antennas cancels in every baseline. The phase of the
  `reference_antenna` is zero.
- A factor on the amplitudes of all antennas looks like a fainter sky. Every
  `amplitude` therefore states its `mean`, the mean log-amplitude over the
  antennas and the times, one number per feed. `[delta, 0.0]` sets it, which
  fits a sky with a free flux. A prior, `[normal, 0.0, 0.1]`, learns it as
  one number, which fits data with a calibrator of known flux. The models of
  the section give the deviations from the mean.

The names `antennas` and `mean` are reserved, no model can have them.

The other terms are built the same way from sections of models:

```yaml
calibration:
  bandpass:                         # exp(amplitude + 1j * phase) over frequency
    reference_antenna: 1
    amplitude:
      mean: [delta, 0.0]            # next to a gain, the gain has the constant
      wiener: {dt: 2.0e6, intercept: [0.0, 0.1], deviations: [0.1, 0.05]}  # dt in Hz
  delay:                            # exp(2j * pi * (nu - nu_ref) * tau)
    reference_antenna: 1
    reference_frequency: 1.0e11     # Hz, default: the mean of the frequencies
    delay:                          # tau in seconds
      constant: {prior: [normal, 0.0, 1.0e-9]}
  leakage:                          # [[1, d_12], [d_21, 1]], constant
    real:                           # of d_12 and d_21
      mean: [delta, 0.0]
      constant: {prior: [normal, 0.0, 0.05]}
    imag:
      mean: [delta, 0.0]
      constant: {prior: [normal, 0.0, 0.05]}
```

The Jones matrix of an antenna is the product gain, bandpass, delay, leakage,
whatever the order of the entries in the YAML. The leakage acts first on the
signal. It mixes the feeds, so the response has to predict all four
correlation products: `interferometry_response(..., full_coherency=True)`.

A leakage states its `mean` like an amplitude: the leakage that all antennas
share looks like a polarized sky.

The feed rotation is the one term without models. It is computed from the
positions of the antennas, the direction of the field and the times:

```yaml
calibration:
  feed_rotation:
    parallactic_angle: 1            # 1 and 0: alt-azimuth mounts
    elevation: 0
    antennas:
      7: {parallactic_angle: 0}     # one equatorial mount
```

It depends on the direction of the field, so it belongs to one observation
and is built for each: `build_feed_rotation(config.feed_rotation, observation)`,
appended to the list of `build_jones_matrices`. It acts first on the signal,
before the leakage.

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
from .registry import ANTENNAS_KEY, MEAN_KEY, MODELS, register_model
from .terms import (
    AMPLITUDE_KEY,
    BANDPASS_KEY,
    DELAY_KEY,
    ELEVATION_KEY,
    FEED_ROTATION_KEY,
    GAIN_KEY,
    IMAG_KEY,
    LEAKAGE_KEY,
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
