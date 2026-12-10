from dataclasses import dataclass
from typing import Callable, overload
from plum import dispatch


@dataclass(frozen=True)
class StepChange: ...


@dataclass(frozen=True)
class Damped(StepChange):
    mu: float


@dataclass(frozen=True)
class Mixed(StepChange):
    beta: float


@overload
def step_change(t: Damped) -> Callable[[float, float], tuple[float, float]]:
    return lambda scale, shift: (scale, shift - t.mu)


@overload
def step_change(t: Mixed) -> Callable[[float, float], tuple[float, float]]:
    return lambda scale, shift: (t.beta * scale, t.beta * shift + (1 - t.beta))


@overload
def step_change(t: StepChange) -> Callable[[float, float], tuple[float, float]]:
    raise TypeError(f"no step change for {type(t).__name__}")


@dispatch
def step_change(t: StepChange) -> Callable[[float, float], tuple[float, float]]:
    raise TypeError(f"no step change for {type(t).__name__}")
