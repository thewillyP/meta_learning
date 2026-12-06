from functools import reduce
from typing import Callable, overload
import equinox as eqx
import jax
import jax.numpy as jnp
from plum import dispatch
from pyrsistent import pmap

from ..components.env import Env, Par, St
from ..components.term import Batch, Cell, Learn, Lift, Rename, Reparam, Rflo, Rtrl, Scan, Tensor, Term, Then, Uoro
from ..lib_types import JACOBIAN, PRNG
from ..utility.util import Vector, by_name, to_vector
from .record import keep_left, relabel, restrict_keys, swap_name, without_keys


def outer_key[X, Y](t: Rename[X, Y], key: Callable[[str], PRNG]) -> Callable[[str], PRNG]:
    def outer(name: str) -> str:
        return reduce(swap_name, t.transpositions[::-1], name)

    return lambda name: key(outer(name))


@overload
def init[X, Y](t: Cell[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.origin.init(key)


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
    return relabel(t.transpositions[::-1])(init(t.cell, outer_key(t, key)))


@overload
def init[X, Y](t: Reparam[X, Y], key: Callable[[str], PRNG]) -> Env:
    return t.seed(init(t.cell, key))


@overload
def init[X, Y](t: Scan[X, Y], key: Callable[[str], PRNG]) -> Env:
    return init(t.cell, key)


@overload
def init[X, Y](t: Batch[X, Y], key: Callable[[str], PRNG]) -> Env:
    only_mapped = restrict_keys(t.to_map)
    without_mapped = without_keys(t.to_map)

    def member(i: jax.Array) -> Par:
        def member_key(name: str) -> PRNG:
            return PRNG(jax.random.fold_in(key(name), i))

        member_params = init(t.cell, member_key)
        return only_mapped(member_params)

    mapped_params = eqx.filter_vmap(member)(jnp.arange(t.size))
    unbatched_params = init(t.cell, key)
    shared_params = without_mapped(unbatched_params)
    return keep_left(mapped_params, shared_params)


@overload
def init[X, Y](t: Learn[X, Y], key: Callable[[str], PRNG]) -> Env:
    targets_origin = t.opt.targets_origin(lambda body_key: init(t.body, body_key))
    body_params = init(t.body, key)
    untrained_params = without_keys(t.opt.targets)(body_params)
    saved_weights = targets_origin.init(key)
    kept_params = keep_left(untrained_params, saved_weights)
    hyperparameters = t.opt.origin.init(key)
    return keep_left(kept_params, hyperparameters)


@overload
def init[X, Y](t: Rtrl[X, Y], key: Callable[[str], PRNG]) -> Env:
    return init(t.cell, key)


@overload
def init[X, Y](t: Uoro[X, Y], key: Callable[[str], PRNG]) -> Env:
    return init(t.cell, key)


@overload
def init[X, Y](t: Rflo[X, Y], key: Callable[[str], PRNG]) -> Env:
    return init(t.cell, key)


@overload
def init[X, Y](t: Term[X, Y], key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError(type(t).__name__)


@dispatch
def init[X, Y](t: Term[X, Y], key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError


def start_state[X, Y](
    t: Term[X, Y],
    states: frozenset[str],
    theta: Vector[Par],
    p: Env,
    key: Callable[[str], PRNG],
) -> Callable[[jax.Array], jax.Array]:
    only_states = restrict_keys(states)

    def run(vector: jax.Array) -> jax.Array:
        trained_params = theta.to_param(vector)
        whole_params = keep_left(trained_params, p)
        state = start(t, whole_params, key)
        tracked_state = only_states(state)
        return to_vector(tracked_state).vector

    return run


@overload
def start[X, Y](t: Term[X, Y], p: Env, key: PRNG) -> Env:
    return start(t, p, by_name(key))


@overload
def start[X, Y](t: Cell[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return t.origin.start(p, key)


@overload
def start[X, Y](t: Lift[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return Env()


@overload
def start[X, Y, Z](t: Then[X, Y, Z], p: Env, key: Callable[[str], PRNG]) -> Env:
    return keep_left(start(t.f, p, key), start(t.g, p, key))


@overload
def start[X, Y, U, V](t: Tensor[X, Y, U, V], p: Env, key: Callable[[str], PRNG]) -> Env:
    return keep_left(start(t.f, p, key), start(t.g, p, key))


@overload
def start[X, Y](t: Rename[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    inner_params = relabel(t.transpositions)(p)
    inner_state = start(t.cell, inner_params, outer_key(t, key))
    return relabel(t.transpositions[::-1])(inner_state)


@overload
def start[X, Y](t: Reparam[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return start(t.cell, t.lens.get(p).value, key)


@overload
def start[X, Y](t: Scan[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    scanned_params = restrict_keys(t.to_scan)(p)
    first_step_params = jax.tree.map(lambda a: a[0] if eqx.is_array(a) else a, scanned_params)
    first_params = keep_left(first_step_params, p)
    inside_state = start(t.cell, first_params, key)
    outside_state = without_keys(t.to_reset)(inside_state)
    loop_key = Env(prngs=pmap({t.prng: key(t.prng)}))
    return keep_left(outside_state, loop_key)


@overload
def start[X, Y](t: Batch[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    only_mapped = restrict_keys(t.to_map)
    without_mapped = without_keys(t.to_map)
    shared_params = without_mapped(p)
    mapped_params = only_mapped(p)

    def member(i: jax.Array, member_params: Par) -> St:
        def member_key(name: str) -> PRNG:
            return PRNG(jax.random.fold_in(key(name), i))

        whole_params = keep_left(member_params, shared_params)
        member_state = start(t.cell, whole_params, member_key)
        return only_mapped(member_state)

    mapped_state = eqx.filter_vmap(member)(jnp.arange(t.size), mapped_params)
    first_member_params = jax.tree.map(lambda a: a[0] if eqx.is_array(a) else a, mapped_params)
    first_whole_params = keep_left(first_member_params, shared_params)
    first_state = start(t.cell, first_whole_params, key)
    shared_state = without_mapped(first_state)
    return keep_left(mapped_state, shared_state)


@overload
def start[X, Y](t: Learn[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    targets_origin = t.opt.targets_origin(lambda body_key: init(t.body, body_key))
    kept_params = without_keys(t.opt.state)(p)
    weights = targets_origin.start(p, key)
    memory_params = keep_left(weights, kept_params)
    memory = t.opt.origin.start(memory_params, key)
    learner_state = keep_left(weights, memory)
    body_params = t.opt.reparam.arrow.get((kept_params, learner_state)).value
    whole_params = keep_left(body_params, kept_params)
    body_state = start(t.body, whole_params, key)
    return keep_left(learner_state, body_state)


@overload
def start[X, Y](t: Rtrl[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    s = start(t.cell, p, key)
    theta = to_vector(restrict_keys(t.targets)(p))
    tracked = to_vector(restrict_keys(t.states)(s)).vector
    differentiate = jax.jacfwd if tracked.size > theta.vector.size else jax.jacrev
    sensitivity = JACOBIAN(differentiate(start_state(t.cell, t.states, theta, p, key))(theta.vector))
    return keep_left(s, Env(influences=pmap({t.influence: sensitivity})))


@overload
def start[X, Y](t: Uoro[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    s = start(t.cell, p, key)
    theta = to_vector(restrict_keys(t.targets)(p))
    noise_key, next_key = jax.random.split(key(t.prng))
    state, backward = jax.vjp(start_state(t.cell, t.states, theta, p, key), theta.vector)
    nu = t.distribution(PRNG(noise_key), state.shape)
    (projected,) = backward(nu)
    return keep_left(s, Env(uoros=pmap({t.aux: (nu, projected)}), prngs=pmap({t.prng: PRNG(next_key)})))


@overload
def start[X, Y](t: Rflo[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    return start(Rtrl(t.cell, t.targets, t.states, t.influence), p, key)


@overload
def start[X, Y](t: Term[X, Y], p: Env, key: Callable[[str], PRNG]) -> Env:
    raise NotImplementedError(type(t).__name__)


@dispatch
def start[X, Y](t: Term[X, Y], p: Env, key: PRNG | Callable[[str], PRNG]) -> Env:
    raise NotImplementedError


def init_and_start[X, Y](t: Term[X, Y], key: PRNG) -> tuple[Par, St]:
    init_key, start_key = jax.random.split(key)
    p = init(t, by_name(PRNG(init_key)))
    return p, start(t, p, PRNG(start_key))
