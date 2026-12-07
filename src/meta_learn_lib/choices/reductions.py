from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch


@dataclass(frozen=True)
class Reduction: ...


@dataclass(frozen=True)
class PerEntry(Reduction): ...


@dataclass(frozen=True)
class PerExample(Reduction): ...


@dataclass(frozen=True)
class Total(Reduction): ...


@overload
def counter(t: PerEntry) -> Callable[[jax.Array], jax.Array]:
    return lambda mask: jnp.sum(jnp.where(mask, 1.0, 0.0))


@overload
def counter(t: PerExample) -> Callable[[jax.Array], jax.Array]:
    return lambda mask: jnp.where(jnp.any(mask), 1.0, 0.0)


@overload
def counter(t: Total) -> Callable[[jax.Array], jax.Array]:
    return lambda mask: jnp.zeros(())


@overload
def counter(t: Reduction) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no counter for {type(t).__name__}")


@dispatch
def counter(t: Reduction) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no counter for {type(t).__name__}")
