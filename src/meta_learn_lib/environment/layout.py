from dataclasses import dataclass


@dataclass(frozen=True)
class Scanned:
    length: int


@dataclass(frozen=True)
class Mapped:
    size: int


type Axis = Scanned | Mapped


@dataclass(frozen=True)
class Layout:
    shape: tuple[int, ...]
    axes: tuple[Axis, ...]


def extent(axis: Axis) -> int:
    match axis:
        case Scanned(length):
            return length
        case Mapped(size):
            return size
