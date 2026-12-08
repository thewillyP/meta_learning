from typing import Callable

import equinox as eqx
import hashlib
import jax
import jax.flatten_util
import jax.numpy as jnp
import zlib

from ..lib_types import PRNG


class Vector[T](eqx.Module):
    vector: jax.Array
    to_param: Callable[[jax.Array], T] = eqx.field(static=True)


def zero_tangent_like(value: jax.Array) -> jax.Array:
    return (
        jnp.zeros_like(value)
        if jnp.issubdtype(value.dtype, jnp.inexact)
        else jnp.zeros_like(value, dtype=jax.dtypes.float0)
    )


def zero_cotangent_like[T](tree: T) -> T:
    return jax.tree.map(jnp.zeros_like, eqx.filter(tree, eqx.is_inexact_array))


def add_cotangents[T](a: T, b: T) -> T:
    return eqx.combine(
        jax.tree.map(
            jnp.add,
            eqx.filter(a, eqx.is_inexact_array),
            eqx.filter(b, eqx.is_inexact_array),
        ),
        eqx.filter(a, eqx.is_inexact_array, inverse=True),
    )


def split_static[T](tree: T, filter: Callable[[object], bool]) -> tuple[T, Callable[[T], T]]:
    """Partition at the boundary: array leaves out as the port value, everything else closed over."""
    diff, static = eqx.partition(tree, filter)
    return diff, lambda d: eqx.combine(d, static)


def to_vector[T](tree: T) -> Vector[T]:
    """Convert a pytree to a Vector, which contains a flattened array and non-parameter parts."""
    params, recombine = split_static(tree, eqx.is_inexact_array)
    vector, to_param = jax.flatten_util.ravel_pytree(params)
    if vector.size == 0:
        vector = vector.astype(jnp.result_type(float))
    return Vector(vector=vector, to_param=lambda a: recombine(to_param(a)))


def fold_in(seed: int, *tags: int) -> int:
    words = b"".join(word.to_bytes(8, "little", signed=True) for word in (seed, *tags))
    return int.from_bytes(hashlib.blake2b(words, digest_size=4).digest(), "little")


def by_name(key: PRNG) -> Callable[[str], PRNG]:
    return lambda name: PRNG(jax.random.fold_in(key, zlib.crc32(name.encode())))


def prefixed(names: frozenset[str], prefix: str) -> tuple[tuple[str, str], ...]:
    return tuple((name, prefix + name) for name in sorted(names))


def filter_scan[S, X, Y](
    step: Callable[[S, X], tuple[S, Y]],
    initial: S,
    xs: X,
    length: int | None = None,
    reverse: bool = False,
) -> tuple[S, Y]:
    arr_s, static_s = eqx.partition(initial, eqx.is_array)
    arr_xs, static_x = eqx.partition(xs, eqx.is_array)

    def metadata(s: S, x: X) -> tuple[S, Y]:
        return eqx.filter(step(s, x), eqx.is_array, inverse=True)

    static_next, static_y = eqx.filter_eval_shape(
        metadata,
        initial,
        jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype) if eqx.is_array(x) else x, xs),
    )
    if not eqx.tree_equal(static_s, static_next):
        raise ValueError("scan state metadata must stay constant; use arrays for changing state")

    def run(s: S, x: X) -> tuple[S, Y]:
        return eqx.filter(step(eqx.combine(s, static_s), eqx.combine(x, static_x)), eqx.is_array)

    final, ys = jax.lax.scan(run, arr_s, arr_xs, length, reverse)
    return eqx.combine(final, static_s), eqx.combine(ys, static_y)
