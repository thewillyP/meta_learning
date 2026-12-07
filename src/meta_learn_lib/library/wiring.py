import jax
import jax.numpy as jnp

from ..backend import autodiff
from ..backend.autodiff import R, logged
from ..category.lib_types import Proxy, Unit
from ..language.term import Lift


def copy[X]() -> Lift[X, tuple[X, X]]:
    return Lift(autodiff.copy(Proxy[tuple[X, X]]()))


def fst[X, Z]() -> Lift[tuple[X, Z], X]:
    return Lift(autodiff.fst(Proxy[tuple[X, X, Z]]()))


def add() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def plus(pair: tuple[jax.Array, jax.Array]) -> jax.Array:
        left, right = pair
        return left + right

    return Lift(R(plus))


def last() -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda outputs: outputs[-1]))


def total() -> Lift[jax.Array, jax.Array]:
    return Lift(R(jnp.sum))


def halves() -> Lift[jax.Array, tuple[jax.Array, jax.Array]]:
    def split(x: jax.Array) -> tuple[jax.Array, jax.Array]:
        n = x.shape[0] // 2
        return x[:n], x[n:]

    return Lift(R(split))


def reshape(shape: tuple[int, ...]) -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda x: jnp.reshape(x, shape)))


def log(name: str) -> Lift[jax.Array, jax.Array]:
    return Lift(logged(Proxy[jax.Array](), name, lambda x: x))


def seed() -> Lift[jax.Array, Unit]:
    return Lift(autodiff.learning_rate())
