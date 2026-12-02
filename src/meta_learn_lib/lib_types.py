from typing import NewType
import jax

PRNG = NewType("PRNG", jax.Array)

ACTIVATION = NewType("ACTIVATION", jax.Array)
JACOBIAN = NewType("JACOBIAN", jax.Array)
BIAS = NewType("BIAS", jax.Array)
SCALAR = NewType("SCALAR", jax.Array)
DATA = NewType("DATA", jax.Array)
