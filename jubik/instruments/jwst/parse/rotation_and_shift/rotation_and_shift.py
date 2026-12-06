from enum import Enum
from dataclasses import dataclass
from typing import Any, Union


@dataclass
class LinearConfig:
    order: int = 1
    mode: str = "constant"

    @classmethod
    def from_yaml_dict(cls, settings: dict):
        return cls(
            order=settings.get("order", 1), mode=settings.get("mode", "constant")
        )


@dataclass
class NufftConfig:
    mode: str = "constant"
    upsampfac: float | None = None  # None: 1.25 on CPU, 2.0 on GPU

    @classmethod
    def from_yaml_dict(cls, settings: dict):
        upsampfac = settings.get("upsampfac")
        return cls(
            mode=settings.get("mode", "constant"),
            upsampfac=None if upsampfac is None else float(upsampfac),
        )


# Factory function implementing the Strategy Pattern
def rotation_and_shift_algorithm_config_factory(
    config_dict: dict[str, Any],
) -> Union[LinearConfig, NufftConfig]:
    strategy_map = {
        "linear": LinearConfig,
        "nufft": NufftConfig,
    }

    for key, config_class in strategy_map.items():
        if key in config_dict and config_dict[key] is not None:
            return config_class.from_yaml_dict(config_dict[key])

    raise ValueError(
        "No matching `rotation_and_shift` algorithm found.\n"
        f"Options: {strategy_map.keys()}"
    )
