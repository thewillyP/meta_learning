from dataclasses import dataclass
from typing import Callable
from donotation import do

from ..category.lens import Lens
from ..category.lib_types import Monoid, Proxy
from ..category.paralens import ParaLens
from ..category.writer import Writer, pure
from ..environment.env import HP, Log, Par
from ..environment.origin import Origin, both
from ..environment.record import join, split
from ..lib_types import PRNG


@dataclass(frozen=True)
class Optimizer:
    reparam: ParaLens[Log, HP, HP, Par, Par, Par, Par]
    targets: frozenset[str]
    state: frozenset[str]
    origin: Origin
    targets_origin: Callable[[Callable[[Callable[[str], PRNG]], Par]], Origin]

    def tensor(self, other: "Optimizer") -> "Optimizer":
        if clash := (self.state & other.state) | (self.targets & other.targets):
            raise ValueError(f"in two optimizers: {sorted(clash)}")

        def targets_origin(init_body: Callable[[Callable[[str], PRNG]], Par]) -> Origin:
            return both(self.targets_origin(init_body), other.targets_origin(init_body))

        monoid = self.reparam.monoid
        side_by_side = self.reparam @ other.reparam
        reparam = side_by_side.pre(split(self.state, monoid)).post(join(self.targets, monoid))
        return Optimizer(
            reparam=reparam,
            targets=self.targets | other.targets,
            state=self.state | other.state,
            origin=both(self.origin, other.origin),
            targets_origin=targets_origin,
        )


def optimizer_reparam(
    get: Callable[[HP, Par], Par],
    update: Callable[[HP, Par, Par], Writer[Log, Par]],
    monoid: Monoid[HP, HP],
) -> ParaLens[Log, HP, HP, Par, Par, Par, Par]:
    def run(hz: tuple[HP, Par]) -> Writer[Log, tuple[Par, Callable[[Par], Writer[Log, tuple[HP, Par]]]]]:
        h, z = hz

        @do()
        def backward(dp: Par):
            z_next = yield from update(h, z, dp)
            return pure(Proxy[Log](), (monoid.mempty(h), z_next))

        return pure(Proxy[Log](), (get(h, z), backward))

    return ParaLens(Lens(run), monoid)
