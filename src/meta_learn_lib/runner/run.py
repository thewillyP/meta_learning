import contextlib
import itertools
import zlib
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
import equinox as eqx
import grain
import jax
import jax.numpy as jnp
import numpy as np

from ..data.feed import Feed, dataloader
from ..environment.env import Env
from ..environment.record import fold, recordwise
from ..language.build import build
from ..language.init import init_and_start
from ..language.layout import layout
from ..language.term import Term
from ..lib_types import PRNG
from ..utility.util import fold_in
from .checkpoints import Checkpoint, Checkpoints, StartingFrom, latest, save
from .logs import Logging, LogTo, Scalars, table_of, under
from .reports import Reporter, report


@dataclass(frozen=True)
class Sampler:
    program: Term[tuple[()], tuple[()]]
    feeds: tuple[Feed, ...]
    every: int
    new_draws_each_time: bool
    reporter: Reporter


@dataclass(frozen=True)
class Experiment[Y]:
    program: Term[tuple[()], Y]
    feeds: tuple[Feed, ...]
    root: str
    steps_per_call: int
    calls: int
    global_seed: int
    parameter_seed: int
    loader_seed: int
    prefetch_buffer_size: int
    must_stay_finite: frozenset[str]
    checkpoint_every: int
    log_every: int
    log_title: str
    logs: tuple[LogTo, ...]
    samplers: tuple[Sampler, ...]


def calls[Y](
    experiment: Experiment[Y],
    checkpoints: Checkpoints,
) -> tuple[Checkpoint, Generator[tuple[Checkpoint, Env]]]:
    parameter_seed = fold_in(experiment.global_seed, zlib.crc32(b"parameters"), experiment.parameter_seed)
    whole = experiment.program.scan(to_scan=frozenset(layout(experiment.program)), length=experiment.steps_per_call)
    parameters, start_state = init_and_start(whole, PRNG(jax.random.key(parameter_seed)))
    loader = dataloader(
        layouts=layout(whole),
        feeds=experiment.feeds,
        root=experiment.root,
        global_seed=experiment.global_seed,
        loader_seed=experiment.loader_seed,
    )
    stream = iter(
        grain.experimental.ThreadPrefetchIterDataset(
            loader,
            prefetch_buffer_size=experiment.prefetch_buffer_size,
        )
    )
    machine = build(whole)

    def one_call(parameters: Env, state: Env, data: Env) -> tuple[Env, Env]:
        result = machine.step.arrow.run((recordwise().mappend(parameters, data), (state, ())))
        (next_state, _), _ = result.value
        return next_state, fold(result.log)

    fresh = Checkpoint(state=start_state, loader_position=stream.get_state(), calls_done=0)
    begin = latest(checkpoints, fresh)
    stream.set_state(begin.loader_position)
    if begin.calls_done > 0:
        print(f"Resumed from checkpoint at call {begin.calls_done}.")

    first_data = next(stream)
    jitted = eqx.filter_jit(one_call, donate="all-except-first")
    compiled: Callable[[Env, Env, Env], tuple[Env, Env]] = jitted.lower(parameters, begin.state, first_data).compile()

    def one_after_another() -> Generator[tuple[Checkpoint, Env]]:
        state = begin.state
        remaining = itertools.islice(itertools.chain([first_data], stream), experiment.calls - begin.calls_done)
        try:
            for calls_done, data in enumerate(remaining, start=begin.calls_done + 1):
                state, logs = compiled(parameters, state, data)
                yield Checkpoint(state=state, loader_position=stream.get_state(), calls_done=calls_done), logs
        finally:
            stream.close()

    return begin, one_after_another()


def run[Y](experiment: Experiment[Y], checkpoints: Checkpoints, logging: Logging) -> Env:
    reached, results = calls(experiment, checkpoints)
    with contextlib.closing(results):
        for reached, logs in results:
            first_step = (reached.calls_done - 1) * experiment.steps_per_call
            logging.scalars(table_of(logs, first_step, experiment.log_every))
            if not all(bool(jnp.all(jnp.isfinite(logs.arrays[name]))) for name in experiment.must_stay_finite):
                watched = sorted(experiment.must_stay_finite)
                print(f"[abort] non-finite value in {watched} at call {reached.calls_done}; stopping.")
                break
            if experiment.checkpoint_every > 0 and reached.calls_done % experiment.checkpoint_every == 0:
                logging.flush()
                save(checkpoints, reached)
            for sampler in experiment.samplers:
                if reached.calls_done % sampler.every == 0:
                    sample(experiment, sampler, reached, logging)
    return reached.state


def sample[Y](experiment: Experiment[Y], sampler: Sampler, reached: Checkpoint, logging: Logging) -> None:
    new_draws = fold_in(experiment.global_seed, zlib.crc32(b"sample"), reached.calls_done)
    side_program = replace(
        experiment,
        program=sampler.program,
        feeds=sampler.feeds,
        steps_per_call=1,
        calls=1,
        global_seed=new_draws if sampler.new_draws_each_time else experiment.global_seed,
        checkpoint_every=0,
        samplers=(),
    )
    _, results = calls(side_program, StartingFrom(state=reached.state))
    with contextlib.closing(results):
        _, logs = next(results)
    report(sampler.reporter, logs, reached.calls_done * experiment.steps_per_call, logging)


def evaluate[Y](experiment: Experiment[Y], trained: Env, logging: Logging) -> Scalars:
    tables: list[Scalars] = []
    per_step = under("eval/", logging)

    def keep_and_pass_on(table: Scalars) -> None:
        tables.append(table)
        per_step.scalars(table)

    run(
        experiment,
        StartingFrom(state=trained),
        Logging(scalars=keep_and_pass_on, picture=per_step.picture, flush=logging.flush),
    )
    means = Scalars(
        iterations=tables[-1].iterations[-1:],
        values={label: np.array([np.nanmean([table.values[label] for table in tables])]) for label in tables[0].values},
    )
    under("eval_accumulated/", logging).scalars(means)
    return means
