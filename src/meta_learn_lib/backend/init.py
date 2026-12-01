from functools import reduce
from typing import Callable, overload
import jax
from plum import dispatch

from ..components.env import Env
from ..components.term import Cell, Lift, Rename, Reparam, Tensor, Term, Then
from ..lib_types import PRNG
from .record import keep_left, relabel, swap_name


@overload
def init[X, Y](t: Term[X, Y], key: PRNG) -> Env:
    return init(t, lambda name: PRNG(reduce(jax.random.fold_in, name.encode(), key)))


@overload
def init[X, Y](t: Cell[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.init(key)


@overload
def init[X, Y](t: Lift[X, Y], key: Callable[[str], PRNG]) -> Env:
    return Env()


@overload
def init[X, Y, Z](t: Then[X, Y, Z], key: Callable[[str], PRNG]) -> Env:
    return keep_left(init(t.f, key), init(t.g, key))


@overload
def init[X, Y, U, V](t: Tensor[X, Y, U, V], key: Callable[[str], PRNG]) -> Env:
    return keep_left(init(t.f, key), init(t.g, key))


@overload
def init[X, Y](t: Rename[X, Y], key: Callable[[str], PRNG]) -> Env:
    def outer(name: str) -> str:
        return reduce(swap_name, t.transpositions[::-1], name)

    return relabel(t.transpositions[::-1])(init(t.cell, lambda name: key(outer(name))))


@overload
def init[X, Y](t: Reparam[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.seed(init(t.cell, key))


@overload
def init[X, Y](t: Term[X, Y], key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError(type(t).__name__)


@dispatch
def init[X, Y](t: Term[X, Y], key: PRNG | Callable[[str], PRNG]) -> Env:
    raise NotImplementedError
