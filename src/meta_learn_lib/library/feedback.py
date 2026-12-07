import jax

from ..choices.initializers import Init
from ..choices.starters import Start
from ..language.term import Term
from .layers import recall, store
from .wiring import concat, copy, drop, fst, identity, last


def fed[Y](
    inner: Term[jax.Array, Y],
    inputs: Term[tuple[()], jax.Array],
    shape: tuple[int, ...],
    token: tuple[str, Init, Start],
) -> Term[tuple[()], Y]:
    return copy() >> (recall(shape, token) @ inputs) >> concat() >> inner


def teacher_forcing[Y](
    main: Term[tuple[()], Y],
    labels: Term[tuple[()], jax.Array],
    shape: tuple[int, ...],
    token: tuple[str, Init, Start],
) -> Term[tuple[()], Y]:
    return copy() >> (main @ (labels >> store(shape, token))) >> fst()


def own_output[Y](
    main: Term[tuple[()], Y],
    carried: Term[Y, jax.Array],
    shape: tuple[int, ...],
    token: tuple[str, Init, Start],
) -> Term[tuple[()], Y]:
    return main >> copy() >> (identity() @ (carried >> store(shape, token))) >> fst()


def memory_scan(
    inner: Term[jax.Array, jax.Array],
    inputs: Term[tuple[()], jax.Array],
    slots: int,
    cell_shape: tuple[int, ...],
    memory: tuple[str, Init, Start],
) -> Term[tuple[()], jax.Array]:
    shape = (slots, *cell_shape)
    slot = copy() >> ((drop() >> inputs) @ identity()) >> concat() >> inner
    return recall(shape, memory) >> slot.scan(frozenset[str](), slots) >> store(shape, memory) >> last()
