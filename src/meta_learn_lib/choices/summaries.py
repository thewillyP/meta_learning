from dataclasses import dataclass
from typing import Callable, overload
from plum import dispatch
from pyrsistent import pmap

from ..environment.env import Env, Log
from ..environment.record import entries
from ..utility.util import to_vector


@dataclass(frozen=True)
class Summary: ...


@dataclass(frozen=True)
class Values(Summary): ...


@overload
def summarize(t: Values) -> Callable[[str, Env], Log]:
    def per_name(label: str, record: Env) -> Log:
        return Env(arrays=pmap({"/".join((label, name)): to_vector(value).vector for name, value in entries(record)}))

    return per_name


@overload
def summarize(t: Summary) -> Callable[[str, Env], Log]:
    raise TypeError(f"no summary for {type(t).__name__}")


@dispatch
def summarize(t: Summary) -> Callable[[str, Env], Log]:
    raise TypeError(f"no summary for {type(t).__name__}")
