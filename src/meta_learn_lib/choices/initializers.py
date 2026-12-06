from dataclasses import dataclass
from typing import Callable, overload
import jax
from plum import dispatch

from ..lib_types import PRNG
from ..utility.distributions import scaled, uniform_unit


@dataclass(frozen=True)
class Init: ...


@dataclass(frozen=True)
class Zeros(Init): ...


@dataclass(frozen=True)
class Constant(Init):
    value: float


@dataclass(frozen=True)
class Normal(Init):
    std: float


@dataclass(frozen=True)
class LecunNormal(Init): ...


@dataclass(frozen=True)
class PytorchUniform(Init): ...


@dataclass(frozen=True)
class PytorchBias(Init):
    n_in: int


@dataclass(frozen=True)
class Orthogonal(Init): ...


@overload
def initializer(t: Zeros) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.zeros


@overload
def initializer(t: Constant) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.constant(t.value)


@overload
def initializer(t: Normal) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.normal(t.std)


@overload
def initializer(t: LecunNormal) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.variance_scaling(1.0, "fan_in", "normal", in_axis=-1, out_axis=-2)


@overload
def initializer(t: PytorchUniform) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.variance_scaling(1 / 3, "fan_in", "uniform", in_axis=-1, out_axis=-2)


@overload
def initializer(t: PytorchBias) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return scaled(uniform_unit, (3 * t.n_in) ** -0.5)


@overload
def initializer(t: Orthogonal) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    return jax.nn.initializers.orthogonal()


@overload
def initializer(t: Init) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    raise TypeError(f"no initializer for {type(t).__name__}")


@dispatch
def initializer(t: Init) -> Callable[[PRNG, tuple[int, ...]], jax.Array]:
    raise TypeError(f"no initializer for {type(t).__name__}")
