import jax
import jax.numpy as jnp
import optax

from ..backend.autodiff import R
from ..category.lib_types import Proxy
from ..category.writer import Writer, pure
from ..choices.reductions import Reduction, counter
from ..choices.starters import no_state
from ..environment.env import Env, Log, Par, St
from ..language.term import Cell, Lift


def squared_error(
    target: str,
    mask_value: float,
    reduction: Reduction,
) -> Cell[jax.Array, tuple[jax.Array, jax.Array]]:
    count = counter(reduction)

    def step(p: Par, s: St, prediction: jax.Array) -> Writer[Log, tuple[St, tuple[jax.Array, jax.Array]]]:
        y = p.data[target]
        mask = y != mask_value
        errors = jnp.where(mask, optax.losses.squared_error(prediction, y), 0.0)
        return pure(Proxy[Log](), (s, (jnp.sum(errors), count(mask))))

    return Cell(step, no_state(lambda key: Env()))


def masked_mean() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def divide(sums_and_counts: tuple[jax.Array, jax.Array]) -> jax.Array:
        sums, counts = sums_and_counts
        return jnp.sum(sums) / jnp.maximum(jnp.sum(counts), 1.0)

    return Lift(R(divide))


def total() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def add(sums_and_counts: tuple[jax.Array, jax.Array]) -> jax.Array:
        sums, _ = sums_and_counts
        return jnp.sum(sums)

    return Lift(R(add))
