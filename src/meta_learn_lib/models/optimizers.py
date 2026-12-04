from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from pyrsistent import pmap

from ..backend.jax import detach, optimizer_reparam
from ..backend.record import recordwise, restrict_keys
from ..category.lib_types import Monoid, Proxy
from ..category.paralens import ParaLens
from ..category.writer import Writer, pure
from ..components.env import HP, Env, Log, Par, St
from ..components.optimizer import Optimizer
from ..lib_types import PRNG, SCALAR
from .initializers import Init, initializer


def exponentiated[T](theta: T, updates: optax.Updates) -> T:
    return jax.tree.map(lambda t, u: t * jnp.exp(u), theta, updates)


def additive[T](theta: T, updates: optax.Updates) -> T:
    return eqx.apply_updates(theta, updates)


def scale_by_sign_of_param() -> optax.GradientTransformation:
    def f(updates: optax.Updates, params: optax.Params | None) -> optax.Updates:
        return jax.tree.map(lambda u, p: u * jnp.sign(p), updates, params)

    return optax.stateless(f)


def add_scalar_wd(wd_value: jax.Array) -> optax.GradientTransformation:
    def f(updates: optax.Updates, params: optax.Params | None) -> optax.Updates:
        return jax.tree.map(lambda u: u + wd_value, updates)

    return optax.stateless(f)


def exponentiated_gradient(
    base: Callable[[HP], optax.GradientTransformation],
    wd: str,
) -> Callable[[HP], optax.GradientTransformation]:
    def make(h: HP) -> optax.GradientTransformation:
        return optax.chain(scale_by_sign_of_param(), add_scalar_wd(h.scalars[wd]), base(h))

    return make


def optimizer(
    make: Callable[[HP], optax.GradientTransformation],
    apply: Callable[[Par, optax.Updates], Par],
    targets: frozenset[str],
    optstate: str,
    monoid: Monoid[HP, HP],
    hyperparameters: Callable[[Callable[[str], PRNG]], HP],
) -> Optimizer:
    def theta(z: Par) -> Par:
        return Env.optstates.over(z, lambda o: o.discard(optstate))

    def update(h: HP, z: Par, dp: Par) -> Writer[Log, Par]:
        params, static = eqx.partition(theta(z), eqx.is_inexact_array)
        updates, optstate_next = make(h).update(eqx.filter(dp, eqx.is_inexact_array), z.optstates[optstate], params)
        return pure(
            Proxy[Log](),
            Env.optstates[optstate].set(eqx.combine(apply(params, updates), static), optstate_next),
        )

    def start(h: HP, trained: Par) -> St:
        return restrict_keys(frozenset({optstate}))(init_optimizer(make, h, trained, optstate))

    return Optimizer(
        reparam=optimizer_reparam(lambda h, z: theta(z), update, monoid),
        targets=targets,
        state=targets | {optstate},
        init=hyperparameters,
        start=start,
    )


def init_optimizer(make: Callable[[HP], optax.GradientTransformation], h: HP, theta: Par, optstate: str) -> Par:
    params, _ = eqx.partition(theta, eqx.is_inexact_array)
    return Env.optstates[optstate].set(theta, make(h).init(params))


def first_order(opt: Optimizer) -> Optimizer:
    return Optimizer(
        ParaLens(opt.reparam.arrow >> detach(Proxy[Par]()), opt.reparam.monoid),
        opt.targets,
        opt.state,
        opt.init,
        opt.start,
    )


def sgd(
    targets: frozenset[str],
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

    return optimizer(make, additive, targets, optstate, recordwise(), hyperparameters)


def sgd_normalized(
    targets: frozenset[str],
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

    return optimizer(make, additive, targets, optstate, recordwise(), hyperparameters)


def adam(
    targets: frozenset[str],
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

    return optimizer(make, additive, targets, optstate, recordwise(), hyperparameters)


def frozen(targets: frozenset[str], optstate: str) -> Optimizer:
    return optimizer(lambda h: optax.set_to_zero(), additive, targets, optstate, recordwise(), lambda key: Env())
