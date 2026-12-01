"""The gain of the antennas, built from the registered models of a config.

The gain of an antenna and feed is `g = exp(a + 1j * phi)`, a diagonal Jones
matrix. The log-amplitude `a` and the phase `phi` are each a sum of models
over time, see `jubik.instruments.resolve.parse.calibration`.

A model knows one antenna and one feed. `build_gain` does what depends on the
observation: it hands the models the times of the data, makes one copy per
feed and antenna, gives single antennas their own models, adds the models of
a section, and sets the phase of the reference antenna to zero.
"""

import jax.numpy as jnp
import nifty.re as jft
import numpy as np
from nifty.re import logger

from ..data.observation import Observation
from ..parse.calibration import (
    AMPLITUDE_KEY,
    GAIN_KEY,
    MODELS,
    PHASE_KEY,
    CalibrationConfig,
    GainConfig,
    QuantityConfig,
)
from .jones import JonesAxes, JonesMatrix, join_models, jones_axes


def build_jones_matrices(
    config: CalibrationConfig | None, observation: Observation, prefix: str = ""
) -> dict[str, JonesMatrix]:
    """The Jones matrices of `observation`, in the order of the matrix product.

    The order is fixed here, not by the YAML, so that reordering the config
    does not change the physics.

    Parameters
    ----------
    config: CalibrationConfig | None
        The parsed `calibration` entry; None means no calibration.
    observation: Observation
        The data the Jones matrices belong to.
    prefix: str
        Starts the name of every latent. Observations with different prefixes
        have independent Jones matrices.

    Returns
    -------
    dict[str, JonesMatrix]
        The terms the config holds by name, for `DICalibration`. Empty without
        a config.
    """
    jones = {}
    if config is not None and config.gain is not None:
        jones[GAIN_KEY] = build_gain(config.gain, observation, prefix + GAIN_KEY)
    return jones


def build_gain(
    config: GainConfig, observation: Observation, prefix: str = GAIN_KEY
) -> JonesMatrix:
    """The gain `exp(amplitude + 1j * phase)` of every antenna and feed.

    Parameters
    ----------
    config: GainConfig
        The models of the log-amplitude and of the phase, and the reference
        antenna.
    observation: Observation
        Provides the feeds, the antennas and the times, see `jones_axes`.
    prefix: str
        Starts the name of every latent: `<prefix>_<quantity>_<model>`, and
        `<prefix>_<quantity>_<antenna>_<model>` for an antenna with its own
        models.

    Returns
    -------
    JonesMatrix
        Diagonal, shape `(n_feed, n_antenna, n_time, 1)`.

    Raises
    ------
    ValueError
        If the reference antenna has no data in the observation, or an
        antenna is given by a name the observation does not know.
    """
    axes = jones_axes(observation)
    amplitude, phase = (
        None
        if section is None
        else _quantity(section, observation, axes, f"{prefix}_{key}")
        for section, key in ((config.amplitude, AMPLITUDE_KEY), (config.phase, PHASE_KEY))
    )

    # the reference antenna has zero phase; its latents stay at the prior
    free = np.ones((1, axes.shape[1], 1))
    if config.reference_antenna is not None:
        reference = _antenna_index(observation, axes, config.reference_antenna)
        if reference is None:
            raise ValueError(
                f"the reference antenna {config.reference_antenna!r} has no data"
            )
        free[0, reference] = 0.0

    def gain(x):
        exponent = 0.0 if amplitude is None else amplitude(x)
        if phase is not None:
            exponent = exponent + 1j * (phase(x) * free)
        return jnp.exp(exponent)[..., None]

    models = [m for m in (amplitude, phase) if m is not None]
    domain, init = join_models(models)
    return JonesMatrix(gain, domain=domain, init=init)


def _quantity(
    config: QuantityConfig, observation: Observation, axes: JonesAxes, prefix: str
) -> jft.Model:
    """The sum of the models of one quantity, shape `(n_feed, n_antenna, n_time)`."""
    n_feed, n_antenna, n_time, _ = axes.shape
    points = axes.times - axes.times[0]

    # the antennas with their own models, each a group of one
    groups = []
    for antenna, models in config.antennas.items():
        index = _antenna_index(observation, axes, antenna)
        if index is None:
            logger.warning(f"{prefix}: antenna {antenna!r} has no data, ignored")
            continue
        groups.append(([index], models, f"{prefix}_{antenna}"))
    own = [members[0] for members, _, _ in groups]
    shared = [a for a in range(n_antenna) if a not in own]
    if shared:
        groups.append((shared, config.models, prefix))

    built = []
    for members, models, label in groups:
        stacked = [
            # one copy of the model per feed and antenna of the group
            jft.VModel(
                jft.VModel(MODELS[name][1](model, points, f"{label}_{name}"), len(members)),
                n_feed,
            )
            for name, model in models.items()
        ]
        built.append((len(members), stacked))
    order = np.argsort([a for members, _, _ in groups for a in members])

    def quantity(x):
        parts = [
            sum(model(x) for model in stacked)
            if stacked
            else jnp.zeros((n_feed, n_members, n_time))
            for n_members, stacked in built
        ]
        return jnp.concatenate(parts, axis=1)[:, order]

    domain, init = join_models([model for _, stacked in built for model in stacked])
    return jft.Model(quantity, domain=domain, init=init)


def _antenna_index(
    observation: Observation, axes: JonesAxes, antenna: int | str
) -> int | None:
    """The position of `antenna`, an id or a name, on the antenna axis; None if
    it has no data in the observation."""
    if isinstance(antenna, str):
        try:
            antenna = observation.antenna_names.index(antenna)
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError(
                f"no antenna named {antenna!r} in the ANTENNA table of the observation"
            ) from error
    index = np.searchsorted(axes.antennas, antenna)
    if index < len(axes.antennas) and axes.antennas[index] == antenna:
        return int(index)
    return None
