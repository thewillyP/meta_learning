from dataclasses import dataclass
from typing import overload
import jax
from plum import dispatch

from ..backend.autodiff import R
from ..language.term import Lift


@dataclass(frozen=True)
class Activation: ...


@dataclass(frozen=True)
class Tanh(Activation): ...


@dataclass(frozen=True)
class Relu(Activation): ...


@dataclass(frozen=True)
class Sigmoid(Activation): ...


@dataclass(frozen=True)
class Softmax(Activation): ...


@dataclass(frozen=True)
class Identity(Activation): ...


@overload
def activation(t: Tanh) -> Lift[jax.Array, jax.Array]:
    return Lift(R(jax.nn.tanh))


@overload
def activation(t: Relu) -> Lift[jax.Array, jax.Array]:
    return Lift(R(jax.nn.relu))


@overload
def activation(t: Sigmoid) -> Lift[jax.Array, jax.Array]:
    return Lift(R(jax.nn.sigmoid))


@overload
def activation(t: Softmax) -> Lift[jax.Array, jax.Array]:
    return Lift(R(jax.nn.softmax))


@overload
def activation(t: Identity) -> Lift[jax.Array, jax.Array]:
    return Lift(R(lambda x: x))


@overload
def activation(t: Activation) -> Lift[jax.Array, jax.Array]:
    raise TypeError(f"no activation for {type(t).__name__}")


@dispatch
def activation(t: Activation) -> Lift[jax.Array, jax.Array]:
    raise TypeError(f"no activation for {type(t).__name__}")
