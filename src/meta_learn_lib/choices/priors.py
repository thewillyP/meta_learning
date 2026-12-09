from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch

from ..lib_types import PRNG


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


@overload
def quantile_function(t: GaussianPrior) -> Callable[[jax.Array], jax.Array]:
    return lambda probability: jax.scipy.stats.norm.ppf(probability, loc=t.mu, scale=jnp.exp(0.5 * t.log_var))


@overload
def quantile_function(t: Prior) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no quantile function for {type(t).__name__}")


@dispatch
def quantile_function(t: Prior) -> Callable[[jax.Array], jax.Array]:
    raise TypeError(f"no quantile function for {type(t).__name__}")


@overload
def draw_function(t: GaussianPrior) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return lambda key, shape: t.mu + jnp.exp(0.5 * t.log_var) * jax.random.normal(key, shape)


@overload
def draw_function(t: Prior) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    raise TypeError(f"no draw function for {type(t).__name__}")


@dispatch
def draw_function(t: Prior) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    raise TypeError(f"no draw function for {type(t).__name__}")
