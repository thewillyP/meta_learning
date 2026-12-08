import itertools
import math
import operator
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast
import grain
import jax.numpy as jnp
import numpy as np
from pyrsistent import pmap

from ..environment.env import Env
from ..environment.layout import Axis, Layout, Mapped, extent
from ..lib_types import DATA
from ..utility.util import fold_in


@dataclass(frozen=True)
class Feed:
    pool: Mapping[str, np.ndarray]
    prefix: str
    shuffle: bool
    padding: Mapping[str, float]


def number_of_examples(pool: Mapping[str, np.ndarray]) -> int:
    return len(next(iter(pool.values())))


def pool_of(
    source: grain.sources.RandomAccessDataSource[Sequence[object]],
    names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    examples = grain.MapDataset.source(source)
    everything = cast(Sequence[np.ndarray], examples.batch(len(examples))[0])
    return dict(zip(names, everything))


def split(pool: Mapping[str, np.ndarray], sizes: tuple[int, ...], seed: int) -> tuple[dict[str, np.ndarray], ...]:
    order = np.random.default_rng(seed).permutation(number_of_examples(pool))
    parts = np.split(order, tuple(itertools.accumulate(sizes)))[: len(sizes)]
    return tuple({field: examples[part] for field, examples in pool.items()} for part in parts)


def draw_axes(asked: Layout, examples: np.ndarray) -> tuple[Axis, ...]:
    walked = examples.ndim - 1 - len(asked.shape)
    return asked.axes[: len(asked.axes) - walked]


def examples_per_batch(axes: tuple[Axis, ...]) -> int:
    inside_out = tuple(reversed(axes))
    examples_inside = itertools.accumulate((extent(axis) for axis in inside_out), operator.mul)
    return next((examples for axis, examples in zip(inside_out, examples_inside) if isinstance(axis, Mapped)), 1)


def one_pass(
    pool: Mapping[str, np.ndarray],
    batch: int,
    shuffle: bool,
    padding: Mapping[str, float],
    seed: int,
) -> dict[str, np.ndarray]:
    count = number_of_examples(pool)
    order = np.random.default_rng(seed).permutation(count) if shuffle else np.arange(count)
    blanks = math.ceil(count / batch) * batch - count
    return {
        field: np.concatenate([examples[order], np.full((blanks, *examples.shape[1:]), padding[field], examples.dtype)])
        for field, examples in pool.items()
    }


def calls_with_axes(
    feed: Feed,
    asked: Mapping[str, Layout],
    axes: tuple[Axis, ...],
    seed: int,
) -> grain.IterDataset[dict[str, np.ndarray]]:
    pool = {field: feed.pool[field] for field in asked}
    batch = examples_per_batch(axes)
    examples_per_call = math.prod(extent(axis) for axis in axes)
    whole_pool = grain.MapDataset.source([pool])
    forever = whole_pool.repeat()
    passes = forever.map_with_index(
        lambda number, whole: one_pass(whole, batch, feed.shuffle, feed.padding, fold_in(seed, number))
    )
    in_order = passes.to_iter_dataset(grain.ReadOptions(num_threads=0, prefetch_buffer_size=0))
    calls = grain.experimental.RebatchIterDataset(in_order, batch_size=examples_per_call)
    return calls.map(
        lambda call: {
            feed.prefix + field: call[field].reshape(tuple(extent(axis) for axis in found.axes) + found.shape)
            for field, found in asked.items()
        }
    )


def calls_of_feed(
    layouts: Mapping[str, Layout],
    feed: Feed,
    seed: int,
) -> list[grain.IterDataset[dict[str, np.ndarray]]]:
    asked = {field: layouts[feed.prefix + field] for field in feed.pool if feed.prefix + field in layouts}
    axes = {field: draw_axes(found, feed.pool[field]) for field, found in asked.items()}
    return [
        calls_with_axes(feed, {field: found for field, found in asked.items() if axes[field] == drawn}, drawn, seed)
        for drawn in set(axes.values())
    ]


def dataloader(layouts: Mapping[str, Layout], feeds: tuple[Feed, ...], seed: int) -> grain.IterDataset[Env]:
    streams = [
        stream
        for feed in feeds
        for stream in calls_of_feed(layouts, feed, fold_in(seed, zlib.crc32(feed.prefix.encode())))
    ]
    side_by_side = cast(
        grain.IterDataset[tuple[dict[str, np.ndarray], ...]],
        grain.experimental.ZipIterDataset(streams),
    )
    return side_by_side.map(
        lambda parts: Env(data=pmap({name: DATA(jnp.asarray(array)) for part in parts for name, array in part.items()}))
    )
