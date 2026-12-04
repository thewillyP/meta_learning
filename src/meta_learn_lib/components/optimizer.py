from dataclasses import dataclass
from typing import Callable

from ..category.paralens import ParaLens
from ..lib_types import PRNG
from .env import HP, Log, Par, St


@dataclass(frozen=True)
class Optimizer:
    reparam: ParaLens[Log, HP, HP, Par, Par, Par, Par]
    targets: frozenset[str]
    state: frozenset[str]
    init: Callable[[Callable[[str], PRNG]], HP]
    start: Callable[[HP, Par], St]
