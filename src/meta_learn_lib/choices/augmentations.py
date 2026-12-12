from dataclasses import dataclass
from typing import Callable, overload
import jax
import jax.numpy as jnp
from plum import dispatch

from ..lib_types import PRNG


@dataclass(frozen=True)
class Augmentation: ...


@dataclass(frozen=True)
class RandomCrop(Augmentation):
    padding: int
    fill: tuple[float, ...]


@dataclass(frozen=True)
class HorizontalFlip(Augmentation):
    probability: float


@overload
def augmenter(kind: RandomCrop) -> Callable[[PRNG, jax.Array], jax.Array]:
    border = ((kind.padding, kind.padding), (kind.padding, kind.padding))

    def crop(key: PRNG, image: jax.Array) -> jax.Array:
        channels, height, width = image.shape
        fill = jnp.asarray(kind.fill, image.dtype)
        padded = jax.vmap(lambda channel, value: jnp.pad(channel, border, constant_values=value))(image, fill)
        top_key, left_key = jax.random.split(key)
        top = jax.random.randint(top_key, (), 0, 2 * kind.padding + 1)
        left = jax.random.randint(left_key, (), 0, 2 * kind.padding + 1)
        return jax.lax.dynamic_slice(padded, (0, top, left), (channels, height, width))

    return crop


@overload
def augmenter(kind: HorizontalFlip) -> Callable[[PRNG, jax.Array], jax.Array]:
    def flip(key: PRNG, image: jax.Array) -> jax.Array:
        flipped = jax.random.bernoulli(key, kind.probability)
        return jax.lax.cond(flipped, lambda: jnp.flip(image, axis=-1), lambda: image)

    return flip


@overload
def augmenter(kind: Augmentation) -> Callable[[PRNG, jax.Array], jax.Array]:
    raise TypeError(f"no augmenter for {type(kind).__name__}")


@dispatch
def augmenter(kind: Augmentation) -> Callable[[PRNG, jax.Array], jax.Array]:
    raise TypeError(f"no augmenter for {type(kind).__name__}")
