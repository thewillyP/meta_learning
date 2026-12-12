from dataclasses import dataclass
from typing import overload
import jax
import numpy as np
from plum import dispatch


@dataclass(frozen=True)
class Cut: ...


@dataclass(frozen=True)
class Whole(Cut): ...


@dataclass(frozen=True)
class Patches(Cut):
    height: int
    width: int


@overload
def cut[A: (np.ndarray, jax.Array)](kind: Whole, image: A) -> A:
    return image


@overload
def cut[A: (np.ndarray, jax.Array)](kind: Patches, image: A) -> A:
    channels, _, width = image.shape
    rows = image.reshape(channels, -1, kind.height, width)
    grid = rows.reshape(*rows.shape[:3], -1, kind.width)
    reading_order = grid.transpose(1, 3, 0, 2, 4)
    return reading_order.reshape(-1, channels, kind.height, kind.width)


@overload
def cut[A: (np.ndarray, jax.Array)](kind: Cut, image: A) -> A:
    raise TypeError(f"no cut for {type(kind).__name__}")


@dispatch
def cut[A: (np.ndarray, jax.Array)](kind: Cut, image: A) -> A:
    raise TypeError(f"no cut for {type(kind).__name__}")
