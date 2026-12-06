from typing import Callable
import equinox as eqx
import jax
import jax.numpy as jnp
from donotation import do
from jaxtyping import PyTree
from pyrsistent import PList, PVector, pmap

from ..category import lens as structural
from ..category.lib_types import Monoid, Proxy, Unit
from ..category.lens import Lens, wiring
from ..category.mealy import Mealy
from ..category.paralens import ParaLens
from ..category.writer import Writer, pure, tell
from ..environment.env import Env
from ..utility.util import add_cotangents, zero_cotangent_like


def autodiff[E, X: PyTree, Y: PyTree](f: Callable[[X], Writer[E, Y]]) -> Lens[E, X, X, Y, Y]:
    def run(x: X) -> Writer[E, tuple[Y, Callable[[Y], Writer[E, X]]]]:
        def split_log(x: X) -> tuple[Y, PVector[E]]:
            w = f(x)
            return w.value, w.log

        y, vjp, log = eqx.filter_vjp(split_log, x, has_aux=True)

        def backward(dy: Y) -> Writer[E, X]:
            (dx,) = vjp(dy)
            return pure(Proxy[E](), dx)

        return Writer((y, backward), log)

    return Lens(run)


def R[X: PyTree, Y: PyTree](f: Callable[[X], Y]) -> Lens[Env, X, X, Y, Y]:
    return autodiff(lambda x: pure(Proxy[Env](), f(x)))


def para_autodiff[E, P: PyTree, X: PyTree, Y: PyTree](
    f: Callable[[P, X], Writer[E, Y]],
    monoid: Monoid[P, P],
) -> ParaLens[E, P, P, X, X, Y, Y]:
    def uncurried(px: tuple[P, X]) -> Writer[E, Y]:
        p, x = px
        return f(p, x)

    return ParaLens(autodiff(uncurried), monoid)


def mealy_autodiff[E, P: PyTree, S: PyTree, X: PyTree, Y: PyTree](
    f: Callable[[P, S, X], Writer[E, tuple[S, Y]]],
    monoid: Monoid[P, P],
) -> Mealy[E, P, P, S, S, X, X, Y, Y]:
    def transition(p: P, sx: tuple[S, X]) -> Writer[E, tuple[S, Y]]:
        s, x = sx
        return f(p, s, x)

    return Mealy(para_autodiff(transition, monoid))


def cut[X](_: Proxy[X]) -> Lens[Env, X, X, X, X]:
    return wiring(Proxy[Env](), lambda x: x, zero_cotangent_like)


def detach[X](_: Proxy[X]) -> Lens[Env, X, X, X, X]:
    return wiring(Proxy[Env](), lambda x: x, jax.lax.stop_gradient)


def copy[X, DX](_: Proxy[tuple[X, DX]]) -> Lens[Env, X, DX, tuple[X, X], tuple[DX, DX]]:
    return structural.copy(Proxy[tuple[Env, X, DX]](), add_cotangents)


def drop[X](_: Proxy[X]) -> Lens[Env, X, X, Unit, Unit]:
    return structural.drop(Proxy[tuple[Env, X, X]](), zero_cotangent_like)


def fst[X, DX, Z](_: Proxy[tuple[X, DX, Z]]) -> Lens[Env, tuple[X, Z], tuple[DX, Z], X, DX]:
    return structural.fst(Proxy[tuple[Env, X, DX, Z, Z]](), zero_cotangent_like)


def snd[Z, X, DX](_: Proxy[tuple[Z, X, DX]]) -> Lens[Env, tuple[Z, X], tuple[Z, DX], X, DX]:
    return structural.snd(Proxy[tuple[Env, Z, Z, X, DX]](), zero_cotangent_like)


def diagonal[X](_: Proxy[X], n: int) -> Lens[Env, X, X, PList[X], PList[X]]:
    return structural.diagonal(Proxy[tuple[Env, X, X]](), n, zero_cotangent_like, add_cotangents)


def learning_rate() -> Lens[Env, jax.Array, jax.Array, Unit, Unit]:
    return Lens(lambda loss: pure(Proxy[Env](), ((), lambda _: pure(Proxy[Env](), jnp.ones_like(loss)))))


def learning_rate_log() -> Lens[Env, jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        copy(Proxy[tuple[jax.Array, jax.Array]]())
        >> learning_rate().first(Proxy[tuple[jax.Array, jax.Array]]())
        >> snd(Proxy[tuple[Unit, jax.Array, jax.Array]]())
    )


def logged[X: PyTree](_: Proxy[X], name: str, f: Callable[[X], jax.Array]) -> Lens[Env, X, X, X, X]:
    @do()
    def run(x: X):
        y = f(x)
        _ = yield from tell(Env(arrays=pmap({name: y})))
        return pure(Proxy[Env](), x)

    return autodiff(run)
