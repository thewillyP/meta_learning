from dataclasses import dataclass
from typing import Callable, overload
import jax
from plum import dispatch

from ..backend.record import recordwise
from ..components.env import Env
from ..lib_types import PRNG
from .initializers import Init


@dataclass(frozen=True)
class Start: ...


@dataclass(frozen=True)
class Stored(Start): ...


@dataclass(frozen=True)
class Fresh(Start): ...


@dataclass(frozen=True)
class Centered(Start):
    noise: Init


@overload
def starter(
    t: Stored,
    kind: Init,
    init_state: Callable[[Init, Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> tuple[Callable[[Callable[[str], PRNG]], Env], Callable[[Env, Callable[[str], PRNG]], Env]]:
    def init(key: Callable[[str], PRNG]) -> Env:
        return init_state(kind, key)

    def start(p: Env, key: Callable[[str], PRNG]) -> Env:
        return copy_state(p)

    return init, start


@overload
def starter(
    t: Fresh,
    kind: Init,
    init_state: Callable[[Init, Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> tuple[Callable[[Callable[[str], PRNG]], Env], Callable[[Env, Callable[[str], PRNG]], Env]]:
    def init(key: Callable[[str], PRNG]) -> Env:
        return Env()

    def start(p: Env, key: Callable[[str], PRNG]) -> Env:
        return init_state(kind, key)

    return init, start


@overload
def starter(
    t: Centered,
    kind: Init,
    init_state: Callable[[Init, Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> tuple[Callable[[Callable[[str], PRNG]], Env], Callable[[Env, Callable[[str], PRNG]], Env]]:
    def init(key: Callable[[str], PRNG]) -> Env:
        return init_state(kind, lambda name: PRNG(jax.random.split(key(name))[0]))

    def start(p: Env, key: Callable[[str], PRNG]) -> Env:
        center_state = copy_state(p)
        noise_state = init_state(t.noise, lambda name: PRNG(jax.random.split(key(name))[1]))
        return recordwise().mappend(center_state, noise_state)

    return init, start


@overload
def starter(
    t: Start,
    kind: Init,
    init_state: Callable[[Init, Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> tuple[Callable[[Callable[[str], PRNG]], Env], Callable[[Env, Callable[[str], PRNG]], Env]]:
    raise TypeError(f"no starter for {type(t).__name__}")


@dispatch
def starter(
    t: Start,
    kind: Init,
    init_state: Callable[[Init, Callable[[str], PRNG]], Env],
    copy_state: Callable[[Env], Env],
) -> tuple[Callable[[Callable[[str], PRNG]], Env], Callable[[Env, Callable[[str], PRNG]], Env]]:
    raise TypeError(f"no starter for {type(t).__name__}")
