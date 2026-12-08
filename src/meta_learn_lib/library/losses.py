from typing import Callable
import jax
import jax.numpy as jnp
import optax
from pyrsistent import pmap

from ..backend.autodiff import R
from ..category.lib_types import Proxy
from ..category.writer import Writer, pure
from ..choices.initializers import Init, initializer
from ..choices.priors import GaussianPrior, Prior, log_density
from ..choices.reductions import Reduction, counter
from ..choices.starters import no_state
from ..environment.env import Env, Log, Par, St
from ..language.term import Cell, Lift
from ..lib_types import PRNG, SCALAR


def masked_sum(
    error: Callable[[jax.Array, jax.Array], jax.Array],
    labeled: Callable[[jax.Array], jax.Array],
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    count = counter(reduction)

    def summed(prediction_and_target: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        prediction, y = prediction_and_target
        unmasked = y != mask_value
        safe_y = jnp.where(unmasked, y, 0.0)
        mask = labeled(unmasked)
        errors = jnp.where(mask, error(prediction, safe_y), 0.0)
        return jnp.sum(errors), count(mask)

    return Lift(R(summed))


def squared_error(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(optax.losses.squared_error, lambda unmasked: unmasked, mask_value, reduction)


def bernoulli(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(
        optax.losses.sigmoid_binary_cross_entropy,
        lambda unmasked: unmasked,
        mask_value,
        reduction,
    )


def cross_entropy(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    return masked_sum(optax.safe_softmax_cross_entropy, jnp.any, mask_value, reduction)


def cross_entropy_with_integer_labels(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def error(logits: jax.Array, y: jax.Array) -> jax.Array:
        return optax.losses.softmax_cross_entropy_with_integer_labels(logits, jnp.asarray(y, dtype=int))

    return masked_sum(error, lambda unmasked: unmasked, mask_value, reduction)


def accuracy(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def correct(logits: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.asarray(jnp.argmax(logits) == jnp.argmax(y), dtype=float)

    return masked_sum(correct, jnp.any, mask_value, reduction)


def accuracy_with_integer_labels(
    mask_value: float,
    reduction: Reduction,
) -> Lift[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    def correct(logits: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.asarray(jnp.argmax(logits) == jnp.asarray(y, dtype=int), dtype=float)

    return masked_sum(correct, lambda unmasked: unmasked, mask_value, reduction)


def weighted_divergence[X](
    divergence: Callable[[X], jax.Array],
    weight: tuple[str, Init],
    mask_value: float,
    reduction: Reduction,
) -> Cell[tuple[X, jax.Array], tuple[jax.Array, jax.Array]]:
    beta, kind = weight
    count = counter(reduction)

    def step(p: Par, s: St, x_and_target: tuple[X, jax.Array]) -> Writer[Log, tuple[St, tuple[jax.Array, jax.Array]]]:
        x, y = x_and_target
        mask = jnp.any(y != mask_value)
        safe_x = jax.tree.map(lambda leaf: jnp.where(mask, leaf, 0.0), x)
        error = jnp.where(mask, p.scalars[beta] * divergence(safe_x), 0.0)
        return pure(Proxy[Log](), (s, (error, count(mask))))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(scalars=pmap({beta: SCALAR(initializer(kind)(key(beta), ()))}))

    return Cell(step, no_state(init))


def kl_gaussian(
    prior: GaussianPrior,
    weight: tuple[str, Init],
    mask_value: float,
    reduction: Reduction,
) -> Cell[tuple[tuple[jax.Array, jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    def divergence(posterior: tuple[jax.Array, jax.Array]) -> jax.Array:
        mu, log_var = posterior
        spread = (jnp.exp(log_var) + (mu - prior.mu) ** 2) / jnp.exp(prior.log_var)
        return -0.5 * jnp.sum(1 + log_var - prior.log_var - spread)

    return weighted_divergence(divergence, weight, mask_value, reduction)


def kl_sampled(
    prior: Prior,
    weight: tuple[str, Init],
    mask_value: float,
    reduction: Reduction,
) -> Cell[tuple[tuple[jax.Array, jax.Array], jax.Array], tuple[jax.Array, jax.Array]]:
    log_p = log_density(prior)

    def divergence(sample: tuple[jax.Array, jax.Array]) -> jax.Array:
        z, log_q_z = sample
        return log_q_z - log_p(z)

    return weighted_divergence(divergence, weight, mask_value, reduction)


def masked_mean() -> Lift[tuple[jax.Array, jax.Array], jax.Array]:
    def divide(sums_and_counts: tuple[jax.Array, jax.Array]) -> jax.Array:
        sums, counts = sums_and_counts
        return jnp.sum(sums) / jnp.maximum(jnp.sum(counts), 1.0)

    return Lift(R(divide))
