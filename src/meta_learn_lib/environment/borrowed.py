from dataclasses import dataclass
from typing import Callable

from ..lib_types import PRNG
from .env import Par
from .origin import Origin


@dataclass(frozen=True)
class Borrowed:
    names: frozenset[str]
    origin: Callable[[Callable[[Callable[[str], PRNG]], Par]], Origin]
