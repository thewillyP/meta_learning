from dataclasses import dataclass
from typing import overload
import numpy as np
import umap
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plum import dispatch

from ..environment.env import Env
from .logs import Logging, Picture


@dataclass(frozen=True)
class Reporter: ...


@dataclass(frozen=True)
class ImageReporter(Reporter):
    title: str
    log: str
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class UmapReporter(Reporter):
    title: str
    points: str
    labels: str


def drawn(figure: Figure) -> np.ndarray:
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3]


def in_two_dimensions(points: np.ndarray) -> np.ndarray:
    if points.shape[1] == 2:
        return points
    return umap.UMAP(n_components=2, n_neighbors=min(15, len(points) - 1)).fit_transform(points)


@overload
def report(kind: ImageReporter, logs: Env, iteration: int, logging: Logging) -> None:
    images = np.asarray(logs.arrays[kind.log])
    mean = np.asarray(kind.mean, dtype=images.dtype).reshape(-1, 1, 1)
    std = np.asarray(kind.std, dtype=images.dtype).reshape(-1, 1, 1)
    shown = np.clip(images * std + mean, 0.0, 1.0)
    for place in np.ndindex(shown.shape[:-3]):
        series = "/".join((kind.log, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=shown[place]))


@overload
def report(kind: UmapReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged_points = np.asarray(logs.arrays[kind.points])
    logged_labels = np.asarray(logs.arrays[kind.labels])
    for place in np.ndindex(logged_points.shape[:-2]):
        points = in_two_dimensions(logged_points[place])
        labels = logged_labels[place].reshape(len(points), -1)
        one_label = labels.shape[1] == 1
        for component in range(labels.shape[1]):
            figure = Figure(figsize=(8, 6))
            axes = figure.subplots()
            scatter = axes.scatter(
                points[:, 0],
                points[:, 1],
                c=labels[:, component],
                cmap="tab10" if one_label else "viridis",
                s=10,
            )
            axes.grid(True, alpha=0.3)
            figure.colorbar(scatter, ax=axes)
            series = "/".join((kind.points, *map(str, place), *(() if one_label else (f"dim{component}",))))
            logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=drawn(figure)))


@overload
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")


@dispatch
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")
