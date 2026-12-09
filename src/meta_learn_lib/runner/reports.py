from collections.abc import Mapping
from dataclasses import dataclass
from typing import overload
import numpy as np
import umap
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from plum import dispatch

from ..data.datasets import Pixels, inverse_pixel_function
from ..environment.env import Env
from .disentanglement import Metric, score
from .logs import Logging, Picture, Scalars, height_width_channels


@dataclass(frozen=True)
class Reporter: ...


@dataclass(frozen=True)
class ImageReporter(Reporter):
    title: str
    log: str
    pixels: Pixels


@dataclass(frozen=True)
class UmapReporter(Reporter):
    title: str
    points: str
    labels: str


@dataclass(frozen=True)
class GridReporter(Reporter):
    title: str
    images: str
    rows: int
    columns: int
    pixels: Pixels


@dataclass(frozen=True)
class LabelledGridReporter(Reporter):
    title: str
    images: str
    points: str
    rows: int
    columns: int
    row_label: str
    column_label: str
    pixels: Pixels


@dataclass(frozen=True)
class PlotReporter(Reporter):
    title: str
    log: str
    x_label: str
    y_label: str
    line_names: tuple[str, ...]


@dataclass(frozen=True)
class DisentanglementReporter(Reporter):
    title: str
    points: str
    factors: str
    metrics: Mapping[str, Metric]


def for_display(images: np.ndarray, pixels: Pixels) -> np.ndarray:
    return np.clip(inverse_pixel_function(pixels)(images), 0.0, 1.0)


def tiled(images: np.ndarray, rows: int, columns: int) -> np.ndarray:
    in_rows = images.reshape(rows, columns, *images.shape[1:])
    return np.block([list(row) for row in in_rows])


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
    shown = for_display(np.asarray(logs.arrays[kind.log]), kind.pixels)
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
def report(kind: GridReporter, logs: Env, iteration: int, logging: Logging) -> None:
    shown = for_display(np.asarray(logs.arrays[kind.images]), kind.pixels)
    for place in np.ndindex(shown.shape[:-4]):
        series = "/".join((kind.images, *map(str, place)))
        whole = tiled(shown[place], kind.rows, kind.columns)
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=whole))


@overload
def report(kind: LabelledGridReporter, logs: Env, iteration: int, logging: Logging) -> None:
    shown = for_display(np.asarray(logs.arrays[kind.images]), kind.pixels)
    logged_points = np.asarray(logs.arrays[kind.points])
    for place in np.ndindex(shown.shape[:-4]):
        figure = Figure(figsize=(max(kind.columns * 0.6, 4), max(kind.rows * 0.6, 4)))
        tiles = figure.subplots(
            nrows=kind.rows,
            ncols=kind.columns,
            squeeze=False,
            gridspec_kw={"wspace": 0.0, "hspace": 0.0},
        )
        for axes, image, point in zip(tiles.flat, shown[place], logged_points[place], strict=True):
            picture = height_width_channels(image)
            axes.imshow(picture, cmap="gray" if picture.ndim == 2 else None, vmin=0.0, vmax=1.0, aspect="auto")
            axes.set_xticks([])
            axes.set_yticks([])
            axes.set_frame_on(False)
            axes.set_xlabel(f"{point[1]:.2f}", fontsize=7)
            axes.set_ylabel(
                f"{point[0]:.2f}",
                fontsize=7,
                rotation="horizontal",
                horizontalalignment="right",
                verticalalignment="center",
            )
            axes.label_outer()
        figure.supxlabel(kind.column_label)
        figure.supylabel(kind.row_label)
        series = "/".join((kind.images, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=drawn(figure)))


@overload
def report(kind: PlotReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged = np.asarray(logs.arrays[kind.log])
    for place in np.ndindex(logged.shape[:-2]):
        figure = Figure(figsize=(8, 4))
        axes = figure.subplots()
        for line, name in zip(logged[place].T, kind.line_names, strict=True):
            axes.plot(line, linewidth=1, label=name)
        axes.set_xlabel(kind.x_label)
        axes.set_ylabel(kind.y_label)
        axes.legend(loc="upper right", fontsize=8)
        axes.grid(True, alpha=0.3)
        series = "/".join((kind.log, *map(str, place)))
        logging.picture(Picture(title=kind.title, series=series, iteration=iteration, pixels=drawn(figure)))


@overload
def report(kind: DisentanglementReporter, logs: Env, iteration: int, logging: Logging) -> None:
    logged_points = np.asarray(logs.arrays[kind.points])
    logged_factors = np.asarray(logs.arrays[kind.factors])
    for place in np.ndindex(logged_points.shape[:-2]):
        latent_means = logged_points[place]
        factors = logged_factors[place].reshape(len(latent_means), -1)
        values = {
            "/".join((kind.title, name, *map(str, place))): np.array([score(metric, latent_means, factors)])
            for name, metric in kind.metrics.items()
        }
        logging.scalars(Scalars(iterations=np.array([iteration]), values=values))


@overload
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")


@dispatch
def report(kind: Reporter, logs: Env, iteration: int, logging: Logging) -> None:
    raise TypeError(f"no report for {type(kind).__name__}")
