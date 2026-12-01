"""The registry of the calibration models.

A model gives the values of one real quantity (a phase, a log-amplitude) of
one antenna and one feed along one axis. A section of a term names models by
the key they are registered under.
"""

from collections.abc import Callable

# the keys of a section that are not models, no model can have these names
ANTENNAS_KEY = "antennas"
MEAN_KEY = "mean"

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
        if name in MODELS or name in (ANTENNAS_KEY, MEAN_KEY):
            raise ValueError(f"the calibration model name {name!r} is taken")
        MODELS[name] = (config, build)
        return build

    return register
