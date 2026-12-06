from dataclasses import dataclass
from typing import Callable

from ..backend.record import keep_left
from ..lib_types import PRNG
from .env import Par, St


@dataclass(frozen=True)
class Origin:
    init: Callable[[Callable[[str], PRNG]], Par]
    start: Callable[[Par, Callable[[str], PRNG]], St]


def both(a: Origin, b: Origin) -> Origin:
    def init(key: Callable[[str], PRNG]) -> Par:
        return keep_left(a.init(key), b.init(key))

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return keep_left(a.start(p, key), b.start(p, key))

    return Origin(init, start)
