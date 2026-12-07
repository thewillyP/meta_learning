import jax

from ..backend.autodiff import R
from ..choices.parametrizations import Parametrization, parametrization
from ..environment.record import over_keys, recordwise
from ..environment.reparametrization import Reparametrization


def elementwise(names: frozenset[str], kind: Parametrization) -> Reparametrization:
    forward, inverse = parametrization(kind)
    return Reparametrization(
        R(over_keys(names, lambda entry: jax.tree.map(forward, entry))),
        recordwise(),
        over_keys(names, lambda entry: jax.tree.map(inverse, entry)),
    )
