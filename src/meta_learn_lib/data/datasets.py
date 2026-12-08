from collections.abc import Callable
from dataclasses import dataclass
from typing import overload

import grain
import numpy as np
import torch
import torchvision
from PIL import Image
from plum import dispatch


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
def cut(kind: Whole, image: np.ndarray) -> np.ndarray:
    return image


@overload
def cut(kind: Patches, image: np.ndarray) -> np.ndarray:
    channels, _, width = image.shape
    rows = image.reshape(channels, -1, kind.height, width)
    grid = rows.reshape(*rows.shape[:3], -1, kind.width)
    reading_order = grid.transpose(1, 3, 0, 2, 4)
    return reading_order.reshape(-1, channels, kind.height, kind.width)


@overload
def cut(kind: Cut, image: np.ndarray) -> np.ndarray:
    raise TypeError(f"no cut for {type(kind).__name__}")


@dispatch
def cut(kind: Cut, image: np.ndarray) -> np.ndarray:
    raise TypeError(f"no cut for {type(kind).__name__}")


def with_spurious_pixel(example: tuple[Image.Image, int]) -> tuple[Image.Image, int]:
    image, label = example
    pixels = np.array(image)
    at = (label * 10) % pixels.shape[0]
    pixels[at, at] = 255
    return Image.fromarray(pixels), label


@overload
def load(kind: Mnist, root: str) -> grain.MapDataset[tuple[np.ndarray, np.ndarray]]:
    files = torchvision.datasets.MNIST(root=root, train=kind.train, download=True)
    examples = grain.MapDataset.source(files)
    marked = examples.map(with_spurious_pixel) if kind.spurious_pixel else examples
    to_pixels = torchvision.transforms.Compose([torchvision.transforms.ToTensor(), pixel_function(kind.pixels)])
    return marked.map(lambda example: (cut(kind.cut, to_pixels(example[0]).numpy()), np.asarray(example[1])))


@overload
def load(kind: Dataset, root: str) -> grain.MapDataset[tuple[np.ndarray, np.ndarray]]:
    raise TypeError(f"no loader for {type(kind).__name__}")


@dispatch
def load(kind: Dataset, root: str) -> grain.MapDataset[tuple[np.ndarray, np.ndarray]]:
    raise TypeError(f"no loader for {type(kind).__name__}")
