import multiprocessing
from abc import abstractmethod
from collections.abc import Iterator
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from functools import cache
from io import BytesIO
from typing import TYPE_CHECKING, Protocol

import numpy as np
import PIL.Image
import pyarrow as pa
from astropy.convolution import Gaussian1DKernel, convolve
from tqdm import tqdm

from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    HSC_TABLE_COLUMNS,
    IMAGE_MODES,
    LS_TABLE_COLUMNS,
    MODALITY_MODES,
    MODE_SURVEYS,
    MODES,
    PLOT_INCHES,
    QUERY_COLUMNS,
    REDSHIFT,
    SEED,
    SPECTRUM_MODES,
    TABLE_MODES,
    TEXT_VIEW_COUNT,
    TEXT_VIEWS,
    TOKEN_SURVEYS,
    VIEW_TYPES,
    VIEWS_PER_PART,
    WEMM_DIM,
    FragmentWriter,
    SpectrumSurvey,
    save_table,
    stored_table,
    table_writer,
)
from alphauniverse.encoding.store import object_ids, observed
from alphauniverse.predictions.artifacts import aion_predictions
from alphauniverse.predictions.artifacts.observations import table_values
from alphauniverse.predictions.store import fitted_basis
from alphauniverse.source import image, predicted_image, samples
from alphauniverse.text_search.text_search import text_model

if TYPE_CHECKING:
    from alphauniverse.build import Build

SAMPLE_WEIGHTS = {
    modality: 8 if mode in TABLE_MODES else 4
    for modality, (mode, _) in MODALITY_MODES.items()
}
SMOOTHING = (1, 2, 3)
PRECISIONS = (3, 4, 5)
SPECTRUM_RANGES: dict[SpectrumSurvey, tuple[float, float]] = {
    "desi": (3600.0, 9824.0),
    "sdss": (3795.8, 9221.5),
}
FLUX_PERCENTILES = (0.5, 99.9)
FLUX_PADDING = 0.1
PLOTTERS = 15
HELD_OUT_GALAXIES = 500


def held_out(build: "Build") -> np.ndarray:
    return np.sort(
        np.random.default_rng(SEED).choice(
            len(build.source), HELD_OUT_GALAXIES, replace=False
        )
    )


def training(build: "Build") -> np.ndarray:
    return np.setdiff1d(np.arange(len(build.source)), held_out(build))


def measured(build: "Build", mode: str, galaxies: np.ndarray) -> np.ndarray:
    """Whether each galaxy has each of the mode's AION modalities observed: a
    catalog column only where its value is finite."""
    found = observed(build.tokens, MODE_SURVEYS[mode])[galaxies, None]
    if mode in TABLE_MODES and mode != REDSHIFT:
        return found & np.isfinite(
            table_values(build.tokens, build.source, mode, galaxies)[0]
        )
    return found


def weights(build: "Build", galaxies: np.ndarray) -> np.ndarray:
    present = {mode: measured(build, mode, galaxies) for mode in MODES}
    columns = []
    for kind, modality in VIEW_TYPES:
        mode, index = MODALITY_MODES[modality]
        if kind == "observed":
            columns.append(present[mode][:, index])
        elif kind == "sample":
            columns.append(np.full(len(galaxies), SAMPLE_WEIGHTS[modality]))
        else:
            columns.append(np.ones(len(galaxies)))
    return np.stack(columns, axis=1)


def augmented(picture: PIL.Image.Image, rng: np.random.Generator) -> PIL.Image.Image:
    choice = rng.integers(len(PIL.Image.Transpose) + 1)
    return (
        picture if choice == 0 else picture.transpose(PIL.Image.Transpose(choice - 1))
    )


@cache
def spectrum_canvas(survey: SpectrumSurvey) -> tuple:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    canvas = FigureCanvasAgg(Figure(figsize=PLOT_INCHES, layout="tight"))
    axes = canvas.figure.subplots()
    (line,) = axes.plot([], [], color="black", linewidth=1)
    axes.set(
        xlim=SPECTRUM_RANGES[survey],
        yticks=[],
        xlabel="Observed wavelength (Å)",
        ylabel=r"Flux density $f_\lambda$ (arbitrary units)",
    )
    return canvas, axes, line


def plotted(
    wavelength: np.ndarray, flux: np.ndarray, survey: SpectrumSurvey, sigma: int
) -> PIL.Image.Image:
    low, high = SPECTRUM_RANGES[survey]
    shown = (wavelength >= low) & (wavelength <= high)
    flux = convolve(
        flux, Gaussian1DKernel(sigma), boundary="extend", preserve_nan=True
    )[shown]
    finite = flux[np.isfinite(flux)]
    bottom, top = np.percentile(finite, FLUX_PERCENTILES) if finite.size else (0, 1)
    padding = FLUX_PADDING * (top - bottom)
    canvas, axes, line = spectrum_canvas(survey)
    line.set_data(wavelength[shown], flux)
    axes.set_ylim(bottom - padding, top + padding)
    canvas.draw()
    return PIL.Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")


def catalog_text(mode: str, index: int, value: float, rng: np.random.Generator) -> str:
    column = (
        REDSHIFT
        if mode == REDSHIFT
        else (HSC_TABLE_COLUMNS if mode == "hsc_table" else LS_TABLE_COLUMNS)[index]
    )
    return f"{column.partition('-')[0]}: {value:.{rng.choice(PRECISIONS)}g}"


def realized(
    build: "Build",
    modality: str,
    kind: str,
    galaxies: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> list[PIL.Image.Image] | list[str]:
    mode, index = MODALITY_MODES[modality]
    if kind == "aion_prediction":
        predicted = build.aion_predictions.prediction(mode, galaxies)
    elif kind == "sample":
        predicted = aion_predictions.sampled(
            build.predictions.take(galaxies, QUERY_COLUMNS[mode]),
            mode,
            rng,
            fitted_basis(build.predictions),
        )
    if mode in IMAGE_MODES:
        survey = IMAGE_MODES[mode]
        encoded = (
            [image(build.source, galaxy, survey) for galaxy in galaxies.tolist()]
            if kind == "observed"
            else [predicted_image(flux, survey) for flux in predicted]
        )
        return [augmented(PIL.Image.open(BytesIO(found)), rng) for found in encoded]
    if mode in SPECTRUM_MODES:
        survey = SPECTRUM_MODES[mode]
        if kind == "observed":
            cells = build.source.data.column(TOKEN_SURVEYS[survey])
            wavelengths, fluxes = zip(
                *(samples(cells[galaxy]).values() for galaxy in galaxies.tolist())
            )
        else:
            wavelengths, fluxes = [AION_SPECTRUM_GRID] * len(galaxies), predicted
        sigmas = rng.choice(SMOOTHING, len(galaxies))
        surveys = [survey] * len(galaxies)
        return list(pool.map(plotted, wavelengths, fluxes, surveys, sigmas))
    values = (
        table_values(build.tokens, build.source, mode, galaxies)[0]
        if kind == "observed"
        else predicted
    )
    return [catalog_text(mode, index, value, rng) for value in values[:, index]]


def documents(
    build: "Build",
    view_type: tuple[str, str],
    galaxies: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> list:
    kind, modality = view_type
    return realized(build, modality, kind, galaxies, rng, pool)


def embedded(
    build: "Build",
    owners: np.ndarray,
    view_types: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> pa.FixedSizeListArray:
    embeddings = np.empty((len(owners), WEMM_DIM), np.float16)
    members = [np.flatnonzero(view_types == kind) for kind in np.unique(view_types)]
    model = text_model()
    with ThreadPoolExecutor(1) as renderer:
        rendering = [
            renderer.submit(
                documents,
                build,
                VIEW_TYPES[view_types[chosen[0]]],
                owners[chosen],
                rng,
                pool,
            )
            for chosen in members
        ]
        for chosen, found in zip(members, rendering):
            embeddings[chosen] = model.encode_document(
                found.result(), normalize_embeddings=True
            )
    return pa.FixedSizeListArray.from_arrays(embeddings.ravel(), WEMM_DIM)


def part(
    build: "Build",
    index: int,
    galaxies: np.ndarray,
    found: np.ndarray,
    pool: Executor,
) -> pa.Table:
    rng = np.random.default_rng([SEED, index])
    chosen = rng.choice(
        found.size, size=VIEWS_PER_PART, p=(found / found.sum()).ravel()
    )
    owners, view_types = np.divmod(chosen, len(VIEW_TYPES))
    owners = galaxies[owners]
    return pa.table(
        {
            "object_id": object_ids(build.tokens).take(owners),
            "view_type": view_types,
            "embedding": embedded(build, owners, view_types, rng, pool),
        },
        schema=TEXT_VIEWS,
    )


def held_out_views(build: "Build", pool: Executor) -> pa.Table:
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(1)[0])
    galaxies = held_out(build)
    owners, view_types = np.nonzero(weights(build, galaxies))
    owners = galaxies[owners]
    return pa.table(
        {
            "object_id": object_ids(build.tokens).take(owners),
            "view_type": view_types,
            "embedding": embedded(build, owners, view_types, rng, pool),
        },
        schema=TEXT_VIEWS,
    )


class ViewWriter(Protocol):
    @abstractmethod
    def write(self, views: pa.Table) -> None:
        """Add a part to the training views."""


class TextViews(Protocol):
    """The training views, written part by part, and the held-out views.

    Each is a table of ``config.TEXT_VIEWS``: each view's galaxy, its type's
    position in ``VIEW_TYPES`` and its WeMM-Embedding embedding.
    """

    @abstractmethod
    def views(self) -> Iterator[pa.Table]:
        """The training views, read in batches."""

    @abstractmethod
    def held_out(self) -> pa.Table:
        """Every held-out view."""

    @abstractmethod
    def writer(self) -> AbstractContextManager[ViewWriter]:
        """Write the training views, a part at a time.

        They appear only once the context exits without an error.
        """

    @abstractmethod
    def save_held_out(self, views: pa.Table) -> None:
        """Write the held-out views."""


class PartWriter:
    def __init__(self, writer: FragmentWriter) -> None:
        self.writer = writer

    def write(self, views: pa.Table) -> None:
        for batch in views.to_batches():
            self.writer.write_batch(batch)


class TextViewFiles:
    """The training views as one table read in batches, and the held-out views."""

    def __init__(self, root: str) -> None:
        self.root = root

    def views(self) -> Iterator[pa.Table]:
        for batch in stored_table(self.root, "text_views").to_batches():
            yield pa.Table.from_batches([batch])

    def held_out(self) -> pa.Table:
        return stored_table(self.root, "text_views_held_out").to_table()

    @contextmanager
    def writer(self) -> Iterator[ViewWriter]:
        with table_writer(self.root, "text_views", TEXT_VIEWS) as writer:
            yield PartWriter(writer)

    def save_held_out(self, views: pa.Table) -> None:
        save_table(self.root, "text_views_held_out", views)


def generate_text_views(build: "Build") -> None:
    galaxies = training(build)
    found = weights(build, galaxies)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(PLOTTERS, mp_context=context) as pool:
        build.text_views.save_held_out(held_out_views(build, pool))
        with build.text_views.writer() as writer:
            for index in tqdm(
                range(TEXT_VIEW_COUNT // VIEWS_PER_PART), desc="text views"
            ):
                writer.write(part(build, index, galaxies, found, pool))
