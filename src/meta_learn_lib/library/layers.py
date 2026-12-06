from typing import Callable
import equinox as eqx
import jax
from pyrsistent import pmap

from ..category.lib_types import Proxy
from ..category.writer import Writer, pure
from ..choices.activations import Activation, activation
from ..choices.initializers import Init, LecunNormal, Orthogonal, Zeros, initializer
from ..choices.norms import Norm, normalizer
from ..choices.starters import Start, no_state, starter
from ..environment.env import Env, Log, Par, St
from ..environment.origin import both
from ..environment.record import restrict_keys
from ..language.term import Cell, Term
from ..lib_types import ACTIVATION, BIAS, PRNG, SCALAR


def source(name: str) -> Cell[tuple[()], jax.Array]:
    def step(p: Par, s: St, _: tuple[()]) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.data[name]))

    return Cell(step, no_state(lambda key: Env()))


def linear_module(n_in: int, n: int, kind: Init, key: PRNG) -> eqx.nn.Linear:
    shell = eqx.nn.Linear(n_in, n, use_bias=False, key=key)
    return eqx.tree_at(lambda layer: layer.weight, shell, initializer(kind)(key, (n, n_in)))


def linear(n_in: int, n: int, weights: tuple[str, Init]) -> Cell[jax.Array, jax.Array]:
    name, kind = weights

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        W = p.linears[name]
        return pure(Proxy[Log](), (s, W(x)))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(linears=pmap({name: linear_module(n_in, n, kind, key(name))}))

    return Cell(step, no_state(init))


def bias(n: int, offset: tuple[str, Init]) -> Cell[jax.Array, jax.Array]:
    name, kind = offset

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        b = p.biases[name]
        return pure(Proxy[Log](), (s, x + b))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(biases=pmap({name: BIAS(initializer(kind)(key(name), (n,)))}))

    return Cell(step, no_state(init))


def norm(n: int, layer: tuple[str, Norm]) -> Cell[jax.Array, jax.Array]:
    name, kind = layer

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.norms[name](x)))

    return Cell(step, no_state(lambda key: Env(norms=pmap({name: normalizer(kind, n)}))))


def recurrent(
    n_in: int,
    n: int,
    w_rec: tuple[str, Init],
    w_in: tuple[str, Init],
    hidden: tuple[str, Init, Start],
) -> Cell[jax.Array, jax.Array]:
    (rec, kind_rec), (inc, kind_inc), (hid, kind_hid, start_kind) = w_rec, w_in, hidden

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        W, U, a = p.linears[rec], p.linears[inc], s.activations[hid]
        return pure(Proxy[Log](), (s, W(a) + U(x)))

    def init_weights(key: Callable[[str], PRNG]) -> Par:
        return Env(
            linears=pmap(
                {
                    rec: linear_module(n, n, kind_rec, key(rec)),
                    inc: linear_module(n_in, n, kind_inc, key(inc)),
                }
            )
        )

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({hid: ACTIVATION(initializer(kind_hid)(key(hid), (n,)))}))

    weights = no_state(init_weights)
    hidden_state = starter(start_kind, init_state, restrict_keys(frozenset({hid})))

    return Cell(step, both(weights, hidden_state))


def leaky(n: int, time_constant: tuple[str, Init], hidden: tuple[str, Init, Start]) -> Cell[jax.Array, jax.Array]:
    (tau, kind_tau), (hid, kind_hid, start_kind) = time_constant, hidden

    def step(p: Par, s: St, a_rec: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        alpha, a = p.scalars[tau], s.activations[hid]
        return pure(Proxy[Log](), (s, (1 - alpha) * a + alpha * a_rec))

    def init_tau(key: Callable[[str], PRNG]) -> Par:
        return Env(
            scalars=pmap(
                {
                    tau: SCALAR(initializer(kind_tau)(key(tau), ())),
                }
            )
        )

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({hid: ACTIVATION(initializer(kind_hid)(key(hid), (n,)))}))

    constant = no_state(init_tau)
    hidden_state = starter(start_kind, init_state, restrict_keys(frozenset({hid})))

    return Cell(step, both(constant, hidden_state))


def store(n: int, hidden: tuple[str, Init, Start]) -> Cell[jax.Array, jax.Array]:
    name, kind, start_kind = hidden

    def step(p: Par, s: St, a_new: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (Env.activations[name].set(s, ACTIVATION(a_new)), a_new))

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({name: ACTIVATION(initializer(kind)(key(name), (n,)))}))

    return Cell(step, starter(start_kind, init_state, restrict_keys(frozenset({name}))))


def rnn(
    n_in: int,
    n: int,
    act: Activation,
    w_rec: str,
    w_in: str,
    offset: str,
    time_constant: tuple[str, Init],
    hidden: tuple[str, Init, Start],
) -> Term[jax.Array, jax.Array]:
    return (
        recurrent(n_in, n, (w_rec, Orthogonal()), (w_in, LecunNormal()), hidden)
        >> bias(n, (offset, Zeros()))
        >> activation(act)
        >> leaky(n, time_constant, hidden)
        >> store(n, hidden)
    )
