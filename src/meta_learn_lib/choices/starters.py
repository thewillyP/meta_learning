from dataclasses import dataclass
from typing import Callable, overload
from plum import dispatch

from ..environment.env import Env
from ..environment.origin import Origin
from ..environment.record import add_noise
from ..lib_types import PRNG
from .initializers import Init, initializer


@dataclass(frozen=True)
class Start: ...


@dataclass(frozen=True)
class Stored(Start): ...


@dataclass(frozen=True)
class Fresh(Start): ...


@dataclass(frozen=True)
class Centered(Start):
    noise: Init


def no_state(init: Callable[[Callable[[str], PRNG]], Env]) -> Origin:
    return Origin(init, lambda p, key: Env())


@overload
def starter(
    t: Stored,
    init_state: Callable[[Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> Origin:

    return Origin(init_state, lambda p, key: copy_state(p))


@overload
def starter(
    t: Fresh,
    init_state: Callable[[Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> Origin:

    return Origin(lambda key: Env(), lambda p, key: init_state(key))


@overload
def starter(
    t: Centered,
    init_state: Callable[[Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> Origin:
    def start(p: Env, key: Callable[[str], PRNG]) -> Env:
        center_state = copy_state(p)
        return add_noise(center_state, initializer(t.noise), key)

    return Origin(init_state, start)


@overload
def starter(
    t: Start,
    init_state: Callable[[Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> Origin:
    raise TypeError(f"no starter for {type(t).__name__}")


@dispatch
def starter(
    t: Start,
    init_state: Callable[[Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> Origin:
    raise TypeError(f"no starter for {type(t).__name__}")
