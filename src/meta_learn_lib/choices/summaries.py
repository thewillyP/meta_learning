from dataclasses import dataclass
from typing import Callable, overload
import equinox as eqx
import optax
from plum import dispatch
from pyrsistent import pmap, pvector

from ..environment.env import Env, Log
from ..environment.record import entries, fold
from ..utility.util import to_vector


@dataclass(frozen=True)
class Summary: ...


@dataclass(frozen=True)
class Values(Summary): ...


@dataclass(frozen=True)
class L2(Summary): ...


@overload
def summarize(t: Values) -> Callable[[str, Env], Log]:
    def per_name(label: str, record: Env) -> Log:
        return Env(arrays=pmap({"/".join((label, name)): to_vector(value).vector for name, value in entries(record)}))

    return per_name


@overload
def summarize(t: L2) -> Callable[[str, Env], Log]:
    def per_name(label: str, record: Env) -> Log:
        return Env(
            arrays=pmap(
                {
                    "/".join((label, name)): optax.tree.norm(eqx.filter(value, eqx.is_inexact_array))
                    for name, value in entries(record)
                }
            )
        )

    return per_name


@overload
def summarize(t: Summary) -> Callable[[str, Env], Log]:
    raise TypeError(f"no summary for {type(t).__name__}")


@dispatch
def summarize(t: Summary) -> Callable[[str, Env], Log]:
    raise TypeError(f"no summary for {type(t).__name__}")


def summarized(logs: tuple[tuple[str, Summary], ...], record: Env) -> Log:
    return fold(pvector(summarize(kind)(label, record) for label, kind in logs))
