from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from pyrsistent import pmap

from ..backend.autodiff import R
from ..category import lens
from ..category.lib_types import Proxy
from ..category.writer import Writer, pure
from ..choices.clips import Clip, clip_transform
from ..choices.parametrizations import Parametrization, parametrization
from ..environment.env import Env, Log, Par
from ..environment.record import over_keys, recordwise, restrict_keys, without_keys
from ..environment.reparametrization import Reparametrization


def elementwise(names: frozenset[str], kind: Parametrization) -> Reparametrization:
    forward, inverse = parametrization(kind)
    return Reparametrization(
        R(over_keys(names, lambda entry: jax.tree.map(forward, entry))),
        recordwise(),
        over_keys(names, lambda entry: jax.tree.map(inverse, entry)),
    )


def gradient_scale(names: frozenset[str], factor: float) -> Reparametrization:
    only_named = restrict_keys(names)
    without_named = without_keys(names)
    merge = recordwise().mappend

    def backward(dp: Par) -> Par:
        gradient, static = eqx.partition(only_named(dp), eqx.is_inexact_array)
        scaled_gradient = eqx.combine(jax.tree.map(lambda g: factor * g, gradient), static)
        return merge(without_named(dp), scaled_gradient)

    return Reparametrization(lens.wiring(Proxy[Log](), lambda p: p, backward), recordwise(), lambda p: p)


def gradient_clip(names: frozenset[str], kind: Clip, memory: str) -> Reparametrization:
    transform = clip_transform(kind)
    only_named = restrict_keys(names)
    without_named = without_keys(names)
    merge = recordwise().mappend

    def run(q: Par) -> Writer[Log, tuple[Par, Callable[[Par], Writer[Log, Par]]]]:
        def backward(dp: Par) -> Writer[Log, Par]:
            gradient, static = eqx.partition(only_named(dp), eqx.is_inexact_array)
            updates, next_memory = transform.update(gradient, q.optstates[memory])
            clipped_gradient = eqx.combine(eqx.filter(updates, eqx.is_inexact_array), static)
            passed_on = merge(without_named(dp), clipped_gradient)
            return pure(Proxy[Log](), Env.optstates[memory].set(passed_on, next_memory))

        return pure(Proxy[Log](), (q, backward))

    def seed(p: Env) -> Env:
        weights = eqx.filter(only_named(p), eqx.is_inexact_array)
        return Env.optstates[memory].set(p, transform.init(weights))

    return Reparametrization(lens.Lens(run), recordwise(), seed)


def broadcast(names: frozenset[str], shape: tuple[int, ...]) -> Reparametrization:
    return Reparametrization(
        lens.identity(Proxy[tuple[Log, Par, Par]]()),
        recordwise(),
        over_keys(names, lambda entry: jax.tree.map(lambda a: jnp.broadcast_to(a, shape) + 0.0, entry)),
    )


def low_rank(weights: str, left: str, right: str, rank: int) -> Reparametrization:
    def expand(q: Env) -> Env:
        A, B = q.arrays[left], q.arrays[right]
        shell = eqx.nn.Linear(B.shape[1], A.shape[0], use_bias=False, key=jax.random.PRNGKey(0))
        layer = eqx.tree_at(lambda m: m.weight, shell, A @ B)
        without_factors = Env.arrays.over(q, lambda a: a.discard(left).discard(right))
        return Env.linears[weights].set(without_factors, layer)

    def seed(p: Env) -> Env:
        u, singular_values, vt = jnp.linalg.svd(p.linears[weights].weight, full_matrices=False)
        root = jnp.sqrt(singular_values[:rank])
        factors = pmap({left: u[:, :rank] * root, right: vt[:rank, :] * root[:, None]})
        without_module = Env.linears.over(p, lambda m: m.discard(weights))
        return Env.arrays.over(without_module, lambda a: a.update(factors))

    return Reparametrization(R(expand), recordwise(), seed)
