"""The models of one section of a term, on the feeds and antennas of `JonesAxes`.

A registered model knows one antenna and one feed, see `models.py`.
`build_antenna_models` does what depends on the axes: it hands the models the
times, makes one copy per feed and antenna, gives single antennas their own
models, and adds the models of a section.
"""

import jax.numpy as jnp
import nifty.re as jft
import numpy as np
from nifty.re import logger

from ..parse.calibration import MODELS, AntennaModelsConfig
from .jones import JonesAxes, join_models


def build_antenna_models(
    config: AntennaModelsConfig, axes: JonesAxes, prefix: str
) -> jft.Model:
    """The sum of the models of one section, e.g. the phase of the gain, for
    every feed and antenna: shape `(n_feed, n_antenna, n_time)`.

    The models get the times of `axes` in seconds after the first one.
    """
    n_feed, n_antenna, n_time, _ = axes.shape
    points = axes.times - axes.times[0]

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
            jft.VModel(
                jft.VModel(MODELS[name][1](model, points, f"{label}_{name}"), len(members)),
                n_feed,
            )
            for name, model in models.items()
        ]
        built.append((len(members), stacked))
    order = np.argsort([a for members, _, _ in groups for a in members])

    def summed(x):
        parts = [
            sum(model(x) for model in stacked)
            if stacked
            else jnp.zeros((n_feed, n_members, n_time))
            for n_members, stacked in built
        ]
        return jnp.concatenate(parts, axis=1)[:, order]

    domain, init = join_models([model for _, stacked in built for model in stacked])
    return jft.Model(summed, domain=domain, init=init)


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
