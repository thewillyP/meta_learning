from ..choices.starters import Start
from ..language.term import Term
from .optimizers import frozen


def validation[X, Y](
    body: Term[X, Y],
    trained: tuple[frozenset[str], Start],
    to_reset: frozenset[str],
    optstate: str,
    prng: str,
) -> Term[X, Y]:
    return body.reset(to_reset, prng).learn(frozen(trained, optstate))
