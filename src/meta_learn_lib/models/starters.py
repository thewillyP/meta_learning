from dataclasses import dataclass
from typing import Callable, Sequence, overload
import equinox as eqx
import jax
from jax.typing import DTypeLike
import optax
from plum import dispatch
from pyrsistent import pmap
from pyrsistent.typing import PMap

from ..backend.record import mapwise
from ..components.env import Env
from ..components.origin import Origin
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


def add_noise(state: Env, noise: Init, key: Callable[[str], PRNG]) -> Env:
    def sample(leaf_key: jax.Array, shape: Sequence[int], dtype: DTypeLike) -> jax.Array:
        return initializer(noise)(PRNG(leaf_key), tuple(shape))

    def noisy[V](name: str, value: V) -> V:
        arrays, rest = eqx.partition(value, eqx.is_inexact_array)
        noise_arrays = optax.tree_utils.tree_random_like(key(name), arrays, sample)
        return eqx.combine(optax.tree_utils.tree_add(arrays, noise_arrays), rest)

    def noisy_values[V](values: PMap[str, V]) -> PMap[str, V]:
        return pmap({name: noisy(name, value) for name, value in values.items()})

    return mapwise(noisy_values)(state)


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
        return add_noise(center_state, t.noise, key)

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
