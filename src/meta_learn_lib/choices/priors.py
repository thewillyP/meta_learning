from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch


@dataclass(frozen=True)
class Prior: ...


@dataclass(frozen=True)
class GaussianPrior(Prior):
    mu: float
    log_var: float


@overload
def log_density(t: GaussianPrior) -> Callable[[jax.Array], jax.Array]:
    return lambda z: -0.5 * jnp.sum(jnp.log(2 * jnp.pi) + t.log_var + (z - t.mu) ** 2 / jnp.exp(t.log_var))


@overload
def log_density(t: Prior) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no log density for {type(t).__name__}")


@dispatch
def log_density(t: Prior) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no log density for {type(t).__name__}")
