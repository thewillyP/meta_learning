import contextlib
import os
import sqlite3
from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from typing import cast, overload

import h5py
import numpy as np
from plum import dispatch

from ..environment.env import Env


@dataclass(frozen=True)
class Scalars:
    iterations: np.ndarray
    values: Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Logging:
    write: Callable[[Scalars], None]
    flush: Callable[[], None]


@dataclass(frozen=True)
class LogTo: ...


@dataclass(frozen=True)
class ConsoleLog(LogTo): ...


@dataclass(frozen=True)
class SqliteLog(LogTo):
    directory: str


@dataclass(frozen=True)
class Hdf5Log(LogTo):
    directory: str


def series_of(name: str, logged: np.ndarray) -> dict[str, np.ndarray]:
    per_step = logged.reshape(logged.shape[0], -1).astype(np.float64)
    places = tuple(np.ndindex(logged.shape[1:]))
    return {"/".join((name, *map(str, place))): per_step[:, column] for column, place in enumerate(places)}


def table_of(logs: Env, first_step: int, log_every: int) -> Scalars:
    per_name = (series_of(name, np.asarray(logged)) for name, logged in logs.arrays.items())
    series = {label: column for found in per_name for label, column in found.items()}
    steps = len(next(iter(series.values())))
    iterations = first_step + 1 + np.arange(steps)
    kept = iterations % log_every == 0
    return Scalars(iterations=iterations[kept], values={label: column[kept] for label, column in series.items()})


@contextlib.contextmanager
def console_sink(title: str) -> Generator[Callable[[Scalars], None]]:
    def write(table: Scalars) -> None:
        means = ", ".join(f"{label} {np.nanmean(column):.6g}" for label, column in table.values.items())
        print(f"[{title}] step {table.iterations[-1]}: {means}")

    yield write


@contextlib.contextmanager
def sqlite_sink(directory: str, run_id: str, title: str) -> Generator[Callable[[Scalars], None]]:
    os.makedirs(directory, exist_ok=True)
    database = os.path.join(directory, f"metrics_{run_id}.sqlite")
    connection = sqlite3.connect(database, check_same_thread=False, isolation_level=None)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA mmap_size=268435456")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.execute("PRAGMA wal_autocheckpoint=2000")
    connection.execute("CREATE TABLE IF NOT EXISTS series (id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL)")
    connection.execute(
        """CREATE TABLE IF NOT EXISTS scalar_data (
            series_id INTEGER NOT NULL,
            iteration INTEGER NOT NULL,
            value REAL NOT NULL,
            run_label TEXT
        )"""
    )
    connection.execute(
        """CREATE VIEW IF NOT EXISTS scalars AS
            SELECT s.name AS series, d.iteration AS iteration, d.value AS value, d.run_label AS run_label
            FROM scalar_data d JOIN series s ON d.series_id = s.id
            WHERE d.rowid IN (SELECT MAX(rowid) FROM scalar_data GROUP BY series_id, iteration, run_label)"""
    )
    connection.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    connection.execute("INSERT OR REPLACE INTO meta VALUES ('task_id', ?)", (run_id,))
    connection.execute("INSERT OR IGNORE INTO meta VALUES ('created', ?)", (datetime.now().isoformat(),))

    def series_id(label: str) -> int:
        connection.execute("INSERT OR IGNORE INTO series(name) VALUES (?)", (label,))
        return connection.execute("SELECT id FROM series WHERE name = ?", (label,)).fetchone()[0]

    def write(table: Scalars) -> None:
        ids = {label: series_id(label) for label in table.values}
        rows = [
            (ids[label], int(iteration), float(value), title)
            for label, column in table.values.items()
            for iteration, value in zip(table.iterations, column)
            if np.isfinite(value)
        ]
        connection.execute("BEGIN")
        connection.executemany(
            "INSERT INTO scalar_data(series_id, iteration, value, run_label) VALUES (?, ?, ?, ?)", rows
        )
        connection.execute("COMMIT")

    try:
        yield write
    finally:
        connection.close()


@contextlib.contextmanager
def hdf5_sink(directory: str, run_id: str, title: str) -> Generator[Callable[[Scalars], None]]:
    os.makedirs(directory, exist_ok=True)
    file = h5py.File(os.path.join(directory, f"metrics_{run_id}.h5"), "a")
    file.attrs["task_id"] = run_id
    file.attrs.setdefault("created", datetime.now().isoformat())

    def growing(name: str, dtype: type, blank: float) -> h5py.Dataset:
        if name not in file:
            file.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, fillvalue=blank, chunks=(4096,))
        return cast(h5py.Dataset, file[name])

    def slot_of(steps: h5py.Dataset, step: int) -> int:
        if len(steps) == 0 or steps[-1] < step:
            return len(steps)
        return int(np.searchsorted(steps[:], step))

    def write(table: Scalars) -> None:
        for label, column in table.values.items():
            numbers = growing(label, np.float64, np.nan)
            numbers.attrs["series"] = title
            steps = growing(f"{label}_iterations", np.int32, -1)
            first = slot_of(steps, int(table.iterations[0]))
            last = first + len(table.iterations)
            needed = max(len(numbers), last)
            numbers.resize((needed,))
            steps.resize((needed,))
            numbers[first:last] = column
            steps[first:last] = table.iterations
        file.flush()

    try:
        yield write
    finally:
        file.close()


@overload
def opened(kind: ConsoleLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Callable[[Scalars], None]]:
    return console_sink(title)


@overload
def opened(kind: SqliteLog, run_id: str, title: str) -> contextlib.AbstractContextManager[Callable[[Scalars], None]]:
    return sqlite_sink(kind.directory, run_id, title)


@overload
def opened(kind: Hdf5Log, run_id: str, title: str) -> contextlib.AbstractContextManager[Callable[[Scalars], None]]:
    return hdf5_sink(kind.directory, run_id, title)


@overload
def opened(kind: LogTo, run_id: str, title: str) -> contextlib.AbstractContextManager[Callable[[Scalars], None]]:
    raise TypeError(f"no way to log to {type(kind).__name__}")


@dispatch
def opened(kind: LogTo, run_id: str, title: str) -> contextlib.AbstractContextManager[Callable[[Scalars], None]]:
    raise TypeError(f"no way to log to {type(kind).__name__}")


def under(prefix: str, logging: Logging) -> Logging:
    def write(table: Scalars) -> None:
        logging.write(replace(table, values={prefix + label: column for label, column in table.values.items()}))

    return Logging(write=write, flush=logging.flush)


@contextlib.contextmanager
def in_background(write: Callable[[Scalars], None]) -> Generator[Logging]:
    with ThreadPoolExecutor(max_workers=1) as worker:
        waiting: list[Future[None]] = []

        def flush() -> None:
            while waiting:
                waiting.pop(0).result()

        yield Logging(write=lambda table: waiting.append(worker.submit(write, table)), flush=flush)
        flush()


@contextlib.contextmanager
def logging_to(kinds: tuple[LogTo, ...], run_id: str, title: str) -> Generator[Logging]:
    with contextlib.ExitStack() as stack:
        sinks = [stack.enter_context(opened(kind, run_id, title)) for kind in kinds]

        def write_to_all(table: Scalars) -> None:
            if len(table.iterations) > 0:
                for sink in sinks:
                    sink(table)

        with in_background(write_to_all) as logging:
            yield logging
