import equinox as eqx
import jax
import optax
from pyrsistent import pmap
from pyrsistent.typing import PMap

from ..lib_types import ACTIVATION, BIAS, DATA, JACOBIAN, PRNG, SCALAR
from ..utility.pytree import Field, Record, register_record

type UORO_AUX = tuple[jax.Array, jax.Array]


@register_record
class Env(Record):
    arrays: Field[PMap[str, jax.Array]] = Field(default=pmap())
    biases: Field[PMap[str, BIAS]] = Field(default=pmap())
    scalars: Field[PMap[str, SCALAR]] = Field(default=pmap())
    data: Field[PMap[str, DATA]] = Field(default=pmap())
    activations: Field[PMap[str, ACTIVATION]] = Field(default=pmap())
    linears: Field[PMap[str, eqx.nn.Linear]] = Field(default=pmap())
    grus: Field[PMap[str, eqx.nn.GRUCell]] = Field(default=pmap())
    lstms: Field[PMap[str, eqx.nn.LSTMCell]] = Field(default=pmap())
    convs: Field[PMap[str, eqx.nn.Conv2d]] = Field(default=pmap())
    conv_transposes: Field[PMap[str, eqx.nn.ConvTranspose2d]] = Field(default=pmap())
    norms: Field[PMap[str, eqx.nn.LayerNorm | eqx.nn.GroupNorm | eqx.nn.Identity]] = Field(default=pmap())
    optstates: Field[PMap[str, optax.OptState]] = Field(default=pmap())
    prngs: Field[PMap[str, PRNG]] = Field(default=pmap())
    influences: Field[PMap[str, JACOBIAN]] = Field(default=pmap())
    uoros: Field[PMap[str, UORO_AUX]] = Field(default=pmap())


type Log = Env
type HP = Env
type Par = Env
type St = Env
