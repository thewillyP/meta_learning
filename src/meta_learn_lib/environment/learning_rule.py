from dataclasses import dataclass
from typing import Callable

from ..category.mealy import Mealy
from ..lib_types import PRNG
from .env import Log, Par, St
from .origin import Origin


@dataclass(frozen=True)
class LearningRule[X, Y]:
    on_cell: Callable[[Mealy[Log, Par, Par, St, St, X, X, Y, Y]], Mealy[Log, Par, Par, St, St, X, X, Y, Y]]
    gradient_memory_origin: Callable[[Callable[[Par, Callable[[str], PRNG]], St]], Origin]
