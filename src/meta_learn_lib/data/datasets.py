from collections.abc import Callable
from dataclasses import dataclass
from typing import overload

import grain
import numpy as np
import torch
import torchvision
from PIL import Image
from plum import dispatch

from .feed import pool_of


@dataclass(frozen=True)
class Pixels: ...


@dataclass(frozen=True)
class Normalize(Pixels):
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class Binarize(Pixels):
    threshold: float


@dataclass(frozen=True)
class Raw(Pixels): ...


@dataclass(frozen=True)
class Cut: ...


@dataclass(frozen=True)
class Whole(Cut): ...


@dataclass(frozen=True)
class Patches(Cut):
    height: int
    width: int


@dataclass(frozen=True)
class Dataset: ...


@dataclass(frozen=True)
class Mnist(Dataset):
    train: bool
    pixels: Pixels
    cut: Cut
    spurious_pixel: bool


@overload
def pixel_function(kind: Normalize) -> Callable[[torch.Tensor], torch.Tensor]:
    return torchvision.transforms.Normalize(kind.mean, kind.std)


@overload
def pixel_function(kind: Binarize) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: (pixels > kind.threshold).float()


@overload
def pixel_function(kind: Raw) -> Callable[[torch.Tensor], torch.Tensor]:
    return lambda pixels: pixels


@overload
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@dispatch
def pixel_function(kind: Pixels) -> Callable[[torch.Tensor], torch.Tensor]:
    raise TypeError(f"no pixel function for {type(kind).__name__}")


@overload
def cut(kind: Whole, images: np.ndarray) -> np.ndarray:
    return images


@overload
def cut(kind: Patches, images: np.ndarray) -> np.ndarray:
    count, channels, _, width = images.shape
    rows = images.reshape(count, channels, -1, kind.height, width)
    grid = rows.reshape(*rows.shape[:4], -1, kind.width)
    reading_order = grid.transpose(0, 2, 4, 1, 3, 5)
    return reading_order.reshape(count, -1, channels, kind.height, kind.width)


@overload
def cut(kind: Cut, images: np.ndarray) -> np.ndarray:
    raise TypeError(f"no cut for {type(kind).__name__}")


@dispatch
def cut(kind: Cut, images: np.ndarray) -> np.ndarray:
    raise TypeError(f"no cut for {type(kind).__name__}")


def with_spurious_pixel(example: tuple[Image.Image, int]) -> tuple[Image.Image, int]:
    image, label = example
    pixels = np.array(image)
    at = (label * 10) % pixels.shape[0]
    pixels[at, at] = 255
    return Image.fromarray(pixels), label


@overload
def load(kind: Mnist, root: str, names: tuple[str, str]) -> dict[str, np.ndarray]:
    image_name, label_name = names
    files = torchvision.datasets.MNIST(root=root, train=kind.train, download=True)
    examples = grain.MapDataset.source(files)
    marked = examples.map(with_spurious_pixel) if kind.spurious_pixel else examples
    to_pixels = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), pixel_function(kind.pixels)])
    ready = marked.map(lambda example: (to_pixels(example[0]), example[1]))
    pool = pool_of(examples=ready, names=names)
    return {image_name: cut(kind.cut, pool[image_name]), label_name: pool[label_name]}


@overload
def load(kind: Dataset, root: str, names: tuple[str, str]) -> dict[str, np.ndarray]:
    raise TypeError(f"no loader for {type(kind).__name__}")


@dispatch
def load(kind: Dataset, root: str, names: tuple[str, str]) -> dict[str, np.ndarray]:
    raise TypeError(f"no loader for {type(kind).__name__}")
