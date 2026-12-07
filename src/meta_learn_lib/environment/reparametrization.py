from dataclasses import dataclass
from typing import Callable

from ..category.lens import Lens
from ..category.lib_types import Monoid
from .env import Env, Log, Par


@dataclass(frozen=True)
class Reparametrization:
    lens: Lens[Log, Par, Par, Par, Par]
    monoid: Monoid[Par, Par]
    seed: Callable[[Env], Env]
