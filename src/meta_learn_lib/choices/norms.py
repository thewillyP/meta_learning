from dataclasses import dataclass
from typing import overload
import equinox as eqx
from plum import dispatch


@dataclass(frozen=True)
class Norm: ...


@dataclass(frozen=True)
class LayerNorm(Norm):
    epsilon: float
    use_weight: bool
    use_bias: bool


@dataclass(frozen=True)
class GroupNorm(Norm):
    groups: int
    epsilon: float
    channelwise_affine: bool


@dataclass(frozen=True)
class NoNorm(Norm): ...


@overload
def normalizer(t: LayerNorm, n: int) -> eqx.nn.LayerNorm:
    return eqx.nn.LayerNorm(n, eps=t.epsilon, use_weight=t.use_weight, use_bias=t.use_bias)


@overload
def normalizer(t: GroupNorm, n: int) -> eqx.nn.GroupNorm:
    return eqx.nn.GroupNorm(groups=t.groups, channels=n, eps=t.epsilon, channelwise_affine=t.channelwise_affine)


@overload
def normalizer(t: NoNorm, n: int) -> eqx.nn.Identity:
    return eqx.nn.Identity()


@overload
def normalizer(t: Norm, n: int) -> eqx.nn.LayerNorm | eqx.nn.GroupNorm | eqx.nn.Identity:
    raise TypeError(f"no normalizer for {type(t).__name__}")


@dispatch
def normalizer(t: Norm, n: int) -> eqx.nn.LayerNorm | eqx.nn.GroupNorm | eqx.nn.Identity:
    raise TypeError(f"no normalizer for {type(t).__name__}")
