from typing import Callable
import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
from donotation import do
from pyrsistent import pmap

from ..backend.autodiff import R
from ..category.lib_types import Proxy
from ..category.writer import Writer, pure, tell
from ..choices.activations import Activation, activation
from ..choices.augmentations import Augmentation, augmenter
from ..choices.initializers import Init, LecunNormal, Orthogonal, Zeros, initializer
from ..choices.norms import Norm, normalizer
from ..choices.starters import Start, no_state, starter
from ..choices.summaries import Summary, summarized
from ..environment.env import Env, Log, Par, St
from ..environment.origin import Origin, both
from ..environment.record import keep_left, restrict_keys
from ..language.term import Cell, Lift, Source, Term
from ..lib_types import ACTIVATION, BIAS, PRNG, SCALAR
from .wiring import fst


def source(name: str, shape: tuple[int, ...]) -> Source:
    return Source(name, shape)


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


def bias(shape: tuple[int, ...], offset: tuple[str, Init]) -> Cell[jax.Array, jax.Array]:
    name, kind = offset

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        b = p.biases[name]
        return pure(Proxy[Log](), (s, x + b))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(biases=pmap({name: BIAS(initializer(kind)(key(name), shape))}))

    return Cell(step, no_state(init))


def weighted(weight: tuple[str, Init]) -> Cell[jax.Array, jax.Array]:
    name, kind = weight

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.scalars[name] * x))

    def init(key: Callable[[str], PRNG]) -> Par:
        return Env(scalars=pmap({name: SCALAR(initializer(kind)(key(name), ()))}))

    return Cell(step, no_state(init))


def norm(n: int, layer: tuple[str, Norm]) -> Cell[jax.Array, jax.Array]:
    name, kind = layer

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.norms[name](x)))

    return Cell(step, no_state(lambda key: Env(norms=pmap({name: normalizer(kind, n)}))))


def conv2d(
    c_in: int,
    c_out: int,
    kernel_size: int,
    stride: int,
    padding: int,
    use_bias: bool,
    weights: str,
) -> Cell[jax.Array, jax.Array]:
    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.convs[weights](x)))

    def init(key: Callable[[str], PRNG]) -> Par:
        module = eqx.nn.Conv2d(
            in_channels=c_in,
            out_channels=c_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_bias=use_bias,
            key=key(weights),
        )
        return Env(convs=pmap({weights: module}))

    return Cell(step, no_state(init))


def conv_transpose2d(
    c_in: int,
    c_out: int,
    kernel_size: int,
    stride: int,
    padding: int,
    output_padding: int,
    use_bias: bool,
    weights: str,
) -> Cell[jax.Array, jax.Array]:
    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, p.conv_transposes[weights](x)))

    def init(key: Callable[[str], PRNG]) -> Par:
        module = eqx.nn.ConvTranspose2d(
            in_channels=c_in,
            out_channels=c_out,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            use_bias=use_bias,
            key=key(weights),
        )
        return Env(conv_transposes=pmap({weights: module}))

    return Cell(step, no_state(init))


def max_pool2d(kernel_size: int, stride: int) -> Lift[jax.Array, jax.Array]:
    return Lift(R(eqx.nn.MaxPool2d(kernel_size=kernel_size, stride=stride)))


def avg_pool2d(kernel_size: int, stride: int) -> Lift[jax.Array, jax.Array]:
    return Lift(R(eqx.nn.AvgPool2d(kernel_size=kernel_size, stride=stride)))


def gaussian_sample(prng: str) -> Cell[tuple[jax.Array, jax.Array], jax.Array]:
    def step(p: Par, s: St, moments: tuple[jax.Array, jax.Array]) -> Writer[Log, tuple[St, jax.Array]]:
        mu, log_var = moments
        noise_key, next_key = jax.random.split(s.prngs[prng])
        z = mu + jnp.exp(0.5 * log_var) * jax.random.normal(noise_key, mu.shape, mu.dtype)
        return pure(Proxy[Log](), (Env.prngs[prng].set(s, PRNG(next_key)), z))

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(prngs=pmap({prng: key(prng)}))

    return Cell(step, Origin(lambda key: Env(), start))


def augmented(kind: Augmentation, prng: str) -> Cell[jax.Array, jax.Array]:
    augment = augmenter(kind)

    def step(p: Par, s: St, image: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        draw_key, next_key = jax.random.split(s.prngs[prng])
        return pure(Proxy[Log](), (Env.prngs[prng].set(s, PRNG(next_key)), augment(PRNG(draw_key), image)))

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(prngs=pmap({prng: key(prng)}))

    return Cell(step, Origin(lambda key: Env(), start))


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


def store(shape: tuple[int, ...], hidden: tuple[str, Init, Start]) -> Cell[jax.Array, jax.Array]:
    name, kind, start_kind = hidden

    def step(p: Par, s: St, a_new: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (Env.activations[name].set(s, ACTIVATION(a_new)), a_new))

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({name: ACTIVATION(initializer(kind)(key(name), shape))}))

    return Cell(step, starter(start_kind, init_state, restrict_keys(frozenset({name}))))


def recall(shape: tuple[int, ...], hidden: tuple[str, Init, Start]) -> Cell[tuple[()], jax.Array]:
    name, kind, start_kind = hidden

    def step(p: Par, s: St, _: tuple[()]) -> Writer[Log, tuple[St, jax.Array]]:
        return pure(Proxy[Log](), (s, s.activations[name]))

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({name: ACTIVATION(initializer(kind)(key(name), shape))}))

    return Cell(step, starter(start_kind, init_state, restrict_keys(frozenset({name}))))


def tick[X](name: str) -> Cell[X, X]:
    def step(p: Par, s: St, x: X) -> Writer[Log, tuple[St, X]]:
        return pure(Proxy[Log](), (Env.scalars[name].set(s, SCALAR(s.scalars[name] + 1)), x))

    def start(p: Par, key: Callable[[str], PRNG]) -> St:
        return Env(scalars=pmap({name: SCALAR(jnp.array(0))}))

    return Cell(step, Origin(lambda key: Env(), start))


def observed[X](names: frozenset[str], logs: tuple[tuple[str, Summary], ...]) -> Cell[X, X]:
    only_named = restrict_keys(names)

    @do()
    def step(p: Par, s: St, x: X):
        seen = keep_left(only_named(s), only_named(p))
        _ = yield from tell(summarized(logs, seen))
        return pure(Proxy[Log](), (s, x))

    return Cell(step, no_state(lambda key: Env()))


def influence_observed[X](
    influence: str,
    targets: frozenset[str],
    logs: tuple[tuple[str, Summary], ...],
) -> Cell[X, X]:
    only_targets = restrict_keys(targets)

    @do()
    def step(p: Par, s: St, x: X):
        _, vec_to_target = jax.flatten_util.ravel_pytree(eqx.filter(only_targets(p), eqx.is_inexact_array))
        per_target = jax.vmap(vec_to_target)(s.influences[influence])
        _ = yield from tell(summarized(logs, per_target))
        return pure(Proxy[Log](), (s, x))

    return Cell(step, no_state(lambda key: Env()))


def gru_cell(
    n_in: int,
    n: int,
    use_bias: bool,
    weights: str,
    hidden: tuple[str, Init, Start],
) -> Cell[jax.Array, jax.Array]:
    hid, kind_hid, start_kind = hidden

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, jax.Array]]:
        gates, a = p.grus[weights], s.activations[hid]
        return pure(Proxy[Log](), (s, gates(x, a)))

    def init_weights(key: Callable[[str], PRNG]) -> Par:
        return Env(grus=pmap({weights: eqx.nn.GRUCell(n_in, n, use_bias=use_bias, key=key(weights))}))

    def init_state(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({hid: ACTIVATION(initializer(kind_hid)(key(hid), (n,)))}))

    gate_weights = no_state(init_weights)
    hidden_state = starter(start_kind, init_state, restrict_keys(frozenset({hid})))

    return Cell(step, both(gate_weights, hidden_state))


def lstm_cell(
    n_in: int,
    n: int,
    use_bias: bool,
    weights: str,
    hidden: tuple[str, Init, Start],
    memory: tuple[str, Init, Start],
) -> Cell[jax.Array, tuple[jax.Array, jax.Array]]:
    (hid, kind_hid, start_hid), (mem, kind_mem, start_mem) = hidden, memory

    def step(p: Par, s: St, x: jax.Array) -> Writer[Log, tuple[St, tuple[jax.Array, jax.Array]]]:
        gates, h, c = p.lstms[weights], s.activations[hid], s.activations[mem]
        return pure(Proxy[Log](), (s, gates(x, (h, c))))

    def init_weights(key: Callable[[str], PRNG]) -> Par:
        return Env(lstms=pmap({weights: eqx.nn.LSTMCell(n_in, n, use_bias=use_bias, key=key(weights))}))

    def init_hidden(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({hid: ACTIVATION(initializer(kind_hid)(key(hid), (n,)))}))

    def init_memory(key: Callable[[str], PRNG]) -> Env:
        return Env(activations=pmap({mem: ACTIVATION(initializer(kind_mem)(key(mem), (n,)))}))

    gate_weights = no_state(init_weights)
    hidden_state = starter(start_hid, init_hidden, restrict_keys(frozenset({hid})))
    memory_state = starter(start_mem, init_memory, restrict_keys(frozenset({mem})))

    return Cell(step, both(gate_weights, both(hidden_state, memory_state)))


def rnn(
    n_in: int,
    n: int,
    act: Activation,
    w_rec: str,
    w_in: str,
    offset: str,
    normalization: tuple[str, Norm],
    time_constant: tuple[str, Init],
    hidden: tuple[str, Init, Start],
) -> Term[jax.Array, jax.Array]:
    return (
        recurrent(n_in, n, (w_rec, Orthogonal()), (w_in, LecunNormal()), hidden)
        >> bias((n,), (offset, Zeros()))
        >> norm(n, normalization)
        >> activation(act)
        >> leaky(n, time_constant, hidden)
        >> store((n,), hidden)
    )


def gru(
    n_in: int,
    n: int,
    use_bias: bool,
    weights: str,
    time_constant: tuple[str, Init],
    hidden: tuple[str, Init, Start],
) -> Term[jax.Array, jax.Array]:
    return gru_cell(n_in, n, use_bias, weights, hidden) >> leaky(n, time_constant, hidden) >> store((n,), hidden)


def lstm(
    n_in: int,
    n: int,
    use_bias: bool,
    weights: str,
    time_constant: tuple[str, Init],
    hidden: tuple[str, Init, Start],
    memory: tuple[str, Init, Start],
) -> Term[jax.Array, jax.Array]:
    update_hidden = leaky(n, time_constant, hidden) >> store((n,), hidden)
    update_memory = leaky(n, time_constant, memory) >> store((n,), memory)
    return lstm_cell(n_in, n, use_bias, weights, hidden, memory) >> (update_hidden @ update_memory) >> fst()
