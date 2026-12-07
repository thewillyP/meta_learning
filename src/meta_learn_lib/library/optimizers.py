from dataclasses import replace
from typing import Callable
import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import optax
from donotation import do
from pyrsistent import pmap

from ..backend.autodiff import detach
from ..category.lens import Lens, wiring
from ..category.lib_types import Monoid, Proxy
from ..category.paralens import ParaLens
from ..category.writer import Writer, pure
from ..choices.clips import Clip, clip_transform
from ..choices.initializers import Init, initializer
from ..choices.momenta import Momentum, momentum_step
from ..choices.starters import Start, starter
from ..environment.env import HP, Env, Log, Par, St
from ..environment.optimizer import Optimizer
from ..environment.origin import Origin, both
from ..environment.record import over_keys, recordwise, restrict_keys, without_keys
from ..lib_types import PRNG, SCALAR


def exponentiated[T](theta: T, updates: optax.Updates) -> T:
    return jax.tree.map(lambda t, u: t * jnp.exp(u), theta, updates)


def additive[T](theta: T, updates: optax.Updates) -> T:
    return eqx.apply_updates(theta, updates)


def add_scalar_wd(wd_value: jax.Array) -> optax.GradientTransformation:
    def f(updates: optax.Updates, params: optax.Params | None) -> optax.Updates:
        return jax.tree.map(lambda u: u + wd_value, updates)

    return optax.stateless(f)


def exponentiated_gradient(
    base: Callable[[HP], optax.GradientTransformation],
    wd: str,
) -> Callable[[HP], optax.GradientTransformation]:
    def make(h: HP) -> optax.GradientTransformation:
        return optax.chain(add_scalar_wd(h.scalars[wd]), base(h))

    return make


def optimizer_reparam(
    get: Callable[[HP, Par], Par],
    update: Callable[[HP, Par, Par], Writer[Log, Par]],
    monoid: Monoid[HP, HP],
) -> ParaLens[Log, HP, HP, Par, Par, Par, Par]:
    def run(hz: tuple[HP, Par]) -> Writer[Log, tuple[Par, Callable[[Par], Writer[Log, tuple[HP, Par]]]]]:
        h, z = hz

        @do()
        def backward(dp: Par):
            z_next = yield from update(h, z, dp)
            return pure(Proxy[Log](), (monoid.mempty(h), z_next))

        return pure(Proxy[Log](), (get(h, z), backward))

    return ParaLens(Lens(run), monoid)


def optimizer(
    make: Callable[[HP], optax.GradientTransformation],
    apply: Callable[[Par, optax.Updates], Par],
    trained: tuple[frozenset[str], Start],
    optstate: str,
    monoid: Monoid[HP, HP],
    hyperparameters: Callable[[Callable[[str], PRNG]], HP],
) -> Optimizer:
    targets, start_kind = trained
    only_targets = restrict_keys(targets)
    only_memory = restrict_keys(frozenset({optstate}))

    def theta(z: Par) -> Par:
        return Env.optstates.over(z, lambda o: o.discard(optstate))

    def update(h: HP, z: Par, dp: Par) -> Writer[Log, Par]:
        params, static = eqx.partition(theta(z), eqx.is_inexact_array)
        flat_params, to_params = jax.flatten_util.ravel_pytree(params)
        flat_gradient, _ = jax.flatten_util.ravel_pytree(eqx.filter(dp, eqx.is_inexact_array))
        flat_updates, optstate_next = make(h).update(flat_gradient, z.optstates[optstate], flat_params)
        updates = to_params(jnp.asarray(flat_updates))
        return pure(
            Proxy[Log](),
            Env.optstates[optstate].set(eqx.combine(apply(params, updates), static), optstate_next),
        )

    def start_memory(p: Par, key: Callable[[str], PRNG]) -> St:
        weights = only_targets(p)
        return only_memory(init_optimizer(make, p, weights, optstate))

    def targets_origin(init_body: Callable[[Callable[[str], PRNG]], Par]) -> Origin:
        return starter(start_kind, lambda key: only_targets(init_body(key)), only_targets)

    return Optimizer(
        reparam=optimizer_reparam(lambda h, z: theta(z), update, monoid),
        targets=targets,
        state=targets | {optstate},
        origin=Origin(hyperparameters, start_memory),
        targets_origin=targets_origin,
    )


def init_optimizer(make: Callable[[HP], optax.GradientTransformation], h: HP, theta: Par, optstate: str) -> Par:
    params, _ = eqx.partition(theta, eqx.is_inexact_array)
    flat_params, _ = jax.flatten_util.ravel_pytree(params)
    return Env.optstates[optstate].set(theta, make(h).init(flat_params))


def first_order(opt: Optimizer) -> Optimizer:
    return replace(opt, reparam=ParaLens(opt.reparam.arrow >> detach(Proxy[Par]()), opt.reparam.monoid))


def projected(opt: Optimizer, low: float, high: float) -> Optimizer:
    clip = over_keys(opt.targets, lambda entry: jax.tree.map(lambda a: jnp.clip(a, low, high), entry))

    def backward(grads: tuple[HP, Par]) -> tuple[HP, Par]:
        grad_hyperparameters, next_state = grads
        return grad_hyperparameters, clip(next_state)

    project = wiring(Proxy[Log](), lambda hyperparameters_and_state: hyperparameters_and_state, backward)
    return replace(opt, reparam=ParaLens(project >> opt.reparam.arrow, opt.reparam.monoid))


def scaled(opt: Optimizer, factor: float) -> Optimizer:
    def backward(dp: Par) -> Par:
        return jax.tree.map(lambda g: factor * g, eqx.filter(dp, eqx.is_inexact_array))

    scale = wiring(Proxy[Log](), lambda p: p, backward)
    return replace(opt, reparam=ParaLens(opt.reparam.arrow >> scale, opt.reparam.monoid))


def sign_scaled(opt: Optimizer) -> Optimizer:
    def run(p: Par) -> Writer[Log, tuple[Par, Callable[[Par], Writer[Log, Par]]]]:
        weights = eqx.filter(p, eqx.is_inexact_array)

        def backward(dp: Par) -> Writer[Log, Par]:
            gradient = eqx.filter(dp, eqx.is_inexact_array)
            return pure(Proxy[Log](), jax.tree.map(lambda g, w: g * jnp.sign(w), gradient, weights))

        return pure(Proxy[Log](), (p, backward))

    return replace(opt, reparam=ParaLens(opt.reparam.arrow >> Lens(run), opt.reparam.monoid))


def clipped(opt: Optimizer, kind: Clip, memory: str) -> Optimizer:
    transform = clip_transform(kind)
    without_memory = without_keys(frozenset({memory}))
    only_targets = restrict_keys(opt.targets)

    @do()
    def run(hyperparameters_and_state: tuple[HP, Par]):
        h, z = hyperparameters_and_state
        p, update = yield from opt.reparam.arrow.run((h, without_memory(z)))

        @do()
        def backward(dp: Par):
            gradient, static = eqx.partition(dp, eqx.is_inexact_array)
            updates, next_memory = transform.update(gradient, z.optstates[memory])
            clipped_gradient = eqx.combine(eqx.filter(updates, eqx.is_inexact_array), static)
            grad_hyperparameters, next_state = yield from update(clipped_gradient)
            return pure(Proxy[Log](), (grad_hyperparameters, Env.optstates[memory].set(next_state, next_memory)))

        return pure(Proxy[Log](), (p, backward))

    def start_memory(p: Par, key: Callable[[str], PRNG]) -> St:
        weights = eqx.filter(only_targets(p), eqx.is_inexact_array)
        return Env(optstates=pmap({memory: transform.init(weights)}))

    return replace(
        opt,
        reparam=ParaLens(Lens(run), opt.reparam.monoid),
        state=opt.state | {memory},
        origin=both(opt.origin, Origin(lambda key: Env(), start_memory)),
    )


def sgd(
    trained: tuple[frozenset[str], Start],
    learning_rate: tuple[str, Init],
    weight_decay: tuple[str, Init],
    momentum: tuple[str, Init],
    optstate: str,
) -> Optimizer:
    (lr, kind_lr), (wd, kind_wd), (mom, kind_mom) = learning_rate, weight_decay, momentum

    def make(h: HP) -> optax.GradientTransformation:
        return optax.chain(optax.add_decayed_weights(h.scalars[wd]), optax.sgd(h.scalars[lr], momentum=h.scalars[mom]))

    def hyperparameters(key: Callable[[str], PRNG]) -> HP:
        return Env(
            scalars=pmap(
                {
                    lr: SCALAR(initializer(kind_lr)(key(lr), ())),
                    wd: SCALAR(initializer(kind_wd)(key(wd), ())),
                    mom: SCALAR(initializer(kind_mom)(key(mom), ())),
                }
            )
        )

    return optimizer(make, additive, trained, optstate, recordwise(), hyperparameters)


def sgd_normalized(
    trained: tuple[frozenset[str], Start],
    learning_rate: tuple[str, Init],
    weight_decay: tuple[str, Init],
    momentum: tuple[str, Init],
    optstate: str,
) -> Optimizer:
    (lr, kind_lr), (wd, kind_wd), (mom, kind_mom) = learning_rate, weight_decay, momentum

    def make(h: HP) -> optax.GradientTransformation:
        return optax.chain(
            optax.normalize_by_update_norm(scale_factor=1.0),
            optax.add_decayed_weights(h.scalars[wd]),
            optax.sgd(h.scalars[lr], momentum=h.scalars[mom]),
        )

    def hyperparameters(key: Callable[[str], PRNG]) -> HP:
        return Env(
            scalars=pmap(
                {
                    lr: SCALAR(initializer(kind_lr)(key(lr), ())),
                    wd: SCALAR(initializer(kind_wd)(key(wd), ())),
                    mom: SCALAR(initializer(kind_mom)(key(mom), ())),
                }
            )
        )

    return optimizer(make, additive, trained, optstate, recordwise(), hyperparameters)


def adam(
    trained: tuple[frozenset[str], Start],
    learning_rate: tuple[str, Init],
    weight_decay: tuple[str, Init],
    momentum: tuple[str, Init],
    b2: float,
    eps: float,
    eps_root: float,
    optstate: str,
) -> Optimizer:
    (lr, kind_lr), (wd, kind_wd), (mom, kind_mom) = learning_rate, weight_decay, momentum

    def make(h: HP) -> optax.GradientTransformation:
        return optax.adamw(
            h.scalars[lr], b1=h.scalars[mom], b2=b2, eps=eps, eps_root=eps_root, weight_decay=h.scalars[wd]
        )

    def hyperparameters(key: Callable[[str], PRNG]) -> HP:
        return Env(
            scalars=pmap(
                {
                    lr: SCALAR(initializer(kind_lr)(key(lr), ())),
                    wd: SCALAR(initializer(kind_wd)(key(wd), ())),
                    mom: SCALAR(initializer(kind_mom)(key(mom), ())),
                }
            )
        )

    return optimizer(make, additive, trained, optstate, recordwise(), hyperparameters)


def multiplicative_descent(
    trained: tuple[frozenset[str], Start],
    learning_rate: tuple[str, Init],
    weight_decay: tuple[str, Init],
    momentum: tuple[str, Init],
    momentum_kind: Momentum,
    optstate: str,
) -> Optimizer:
    (lr, kind_lr), (wd, kind_wd), (mom, kind_mom) = learning_rate, weight_decay, momentum
    accumulate = momentum_step(momentum_kind)

    def base(h: HP) -> optax.GradientTransformation:
        return optax.chain(accumulate(h.scalars[mom]), optax.scale(-h.scalars[lr]))

    def hyperparameters(key: Callable[[str], PRNG]) -> HP:
        return Env(
            scalars=pmap(
                {
                    lr: SCALAR(initializer(kind_lr)(key(lr), ())),
                    wd: SCALAR(initializer(kind_wd)(key(wd), ())),
                    mom: SCALAR(initializer(kind_mom)(key(mom), ())),
                }
            )
        )

    return optimizer(exponentiated_gradient(base, wd), exponentiated, trained, optstate, recordwise(), hyperparameters)


def exponentiated_gradient_descent(
    trained: tuple[frozenset[str], Start],
    learning_rate: tuple[str, Init],
    weight_decay: tuple[str, Init],
    momentum: tuple[str, Init],
    momentum_kind: Momentum,
    optstate: str,
) -> Optimizer:
    return sign_scaled(multiplicative_descent(trained, learning_rate, weight_decay, momentum, momentum_kind, optstate))


def frozen(trained: tuple[frozenset[str], Start], optstate: str) -> Optimizer:
    return optimizer(lambda h: optax.set_to_zero(), additive, trained, optstate, recordwise(), lambda key: Env())
