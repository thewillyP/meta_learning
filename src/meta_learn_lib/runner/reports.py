from dataclasses import dataclass
from typing import overload

import numpy as np
from plum import dispatch

from ..environment.env import Env
from .logs import Logging, Picture


@dataclass(frozen=True)
class Reporter: ...


@dataclass(frozen=True)
class ImageReporter(Reporter):
    title: str
    log: str
    mean: tuple[float, ...]
    std: tuple[float, ...]


@overload
def report(kind: ImageReporter, logs: Env, iteration: int, logging: Logging) -> None:
    images = np.asarray(logs.arrays[kind.log])
    mean = np.asarray(kind.mean, dtype=images.dtype).reshape(-1, 1, 1)
    std = np.asarray(kind.std, dtype=images.dtype).reshape(-1, 1, 1)
    shown = np.clip(images * std + mean, 0.0, 1.0)
    for place in np.ndindex(shown.shape[:-3]):
        series = "/".join((kind.log, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=shown[place]))


@overload
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")


@dispatch
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")
