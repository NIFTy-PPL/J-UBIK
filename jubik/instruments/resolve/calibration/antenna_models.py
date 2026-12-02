"""The models of one section of a term, on the feeds and antennas of `JonesAxes`.

A registered model knows one antenna and one feed, see `models.py`.
`build_antenna_models` does what depends on the axes: it makes one copy per
feed and antenna, gives single antennas their own models, and adds the models
of a section. The term says along which axis the models run: it passes the
points, the times for a gain, the frequencies for a bandpass.

A section with the entry `mean`, an amplitude, has that mean over the
antennas and the points whatever the models give: the models are the
deviations from it.
"""

import jax.numpy as jnp
import nifty.re as jft
import numpy as np
from nifty.re import logger

from ....models.distributions import build_parametric_prior_from_prior_config
from ..parse.calibration import MODELS, AntennaModelsConfig
from .jones import JonesAxes, join_models


def build_antenna_models(
    config: AntennaModelsConfig, axes: JonesAxes, points: np.ndarray, prefix: str
) -> jft.Model:
    """The sum of the models of one section, e.g. the phase of the gain, for
    every feed and antenna: shape `(n_feed, n_antenna, n_points)`.

    Parameters
    ----------
    config: AntennaModelsConfig
        The models of the section and of the antennas with their own models.
    axes: JonesAxes
        Provides the feeds and the antennas.
    points: np.ndarray
        Where the models are evaluated, sorted: the times of a gain in
        seconds, the frequencies of a bandpass in Hz, one point for a
        quantity that is constant.
    prefix: str
        Starts the name of every latent.

    Raises
    ------
    ValueError
        If a model does not return one value per point.
    """
    n_feed, n_antenna = axes.shape[:2]

    def build(name, model, prefix):
        built = MODELS[name][1](model, points, prefix)
        if built.target.shape != points.shape:
            raise ValueError(
                f"the calibration model {name!r} returns {built.target.shape}, "
                f"one value per point is {points.shape}"
            )
        return built

    # the antennas with their own models, each a group of one
    groups = []
    for antenna, models in config.antennas.items():
        index = antenna_index(axes, antenna)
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
            jft.VModel(jft.VModel(build(name, model, f"{label}_{name}"), len(members)), n_feed)
            for name, model in models.items()
        ]
        built.append((len(members), stacked))
    order = np.argsort([a for members, _, _ in groups for a in members])

    mean = None if config.mean is None else _mean(config.mean, n_feed, f"{prefix}_mean")

    def summed(x):
        parts = [
            sum(model(x) for model in stacked)
            if stacked
            else jnp.zeros((n_feed, n_members, len(points)))
            for n_members, stacked in built
        ]
        total = jnp.concatenate(parts, axis=1)[:, order]
        if mean is None:
            return total
        # the mean over antennas and points is the entry `mean`, not the models'
        return total - total.mean(axis=(1, 2), keepdims=True) + mean(x)[:, None, None]

    models = [model for _, stacked in built for model in stacked]
    domain, init = join_models(models if mean is None else [*models, mean])
    return jft.Model(summed, domain=domain, init=init)


def _mean(prior, n_feed: int, name: str) -> jft.Model:
    """The mean of a section, `(n_feed,)`: a set value, or one latent per feed."""
    if prior.distribution in ("delta", None):  # set: no latent
        value = jnp.full((n_feed,), float(prior.mean))
        return jft.Model(lambda x: value, domain={}, init=lambda key: {})
    return build_parametric_prior_from_prior_config(
        name, prior, shape=(n_feed,), as_model=True
    )


def antenna_index(axes: JonesAxes, antenna: int | str) -> int | None:
    """The position of `antenna`, an id or a name, on the antenna axis; None if
    it has no data."""
    if isinstance(antenna, str):
        if antenna not in (axes.antenna_names or ()):
            raise ValueError(f"no antenna named {antenna!r} in the ANTENNA table")
        antenna = axes.antenna_names.index(antenna)
    index = np.searchsorted(axes.antennas, antenna)
    if index < len(axes.antennas) and axes.antennas[index] == antenna:
        return int(index)
    return None


def free_antennas(axes: JonesAxes, reference_antenna: int | str | None) -> np.ndarray:
    """One for every antenna, zero for the reference antenna: `(1, n_antenna, 1)`.

    A term multiplies its phase or delay by this, so that the reference
    antenna has zero. Its latents stay at the prior.

    Raises
    ------
    ValueError
        If the reference antenna has no data.
    """
    free = np.ones((1, axes.shape[1], 1))
    if reference_antenna is not None:
        reference = antenna_index(axes, reference_antenna)
        if reference is None:
            raise ValueError(f"the reference antenna {reference_antenna!r} has no data")
        free[0, reference] = 0.0
    return free
