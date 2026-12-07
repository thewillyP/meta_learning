from typing import Callable
import jax
from pyrsistent import pmap

from ..backend.autodiff import R
from ..choices.parametrizations import Parametrization, parametrization
from ..environment.env import Env
from ..environment.record import mapwise, recordwise
from ..environment.reparametrization import Reparametrization


def on_names(names: frozenset[str], f: Callable[[jax.Array], jax.Array]) -> Callable[[Env], Env]:
    return mapwise(lambda m: pmap({k: jax.tree.map(f, v) if k in names else v for k, v in m.items()}))


def through(names: frozenset[str], kind: Parametrization) -> Reparametrization:
    forward, inverse = parametrization(kind)
    return Reparametrization(R(on_names(names, forward)), recordwise(), on_names(names, inverse))
