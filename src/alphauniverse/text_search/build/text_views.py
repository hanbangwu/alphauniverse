import multiprocessing
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from io import BytesIO
from typing import TYPE_CHECKING, Protocol

import lance
import numpy as np
import PIL.Image
import pyarrow as pa
from astropy.convolution import Gaussian1DKernel, convolve
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    HSC_TABLE_COLUMNS,
    IMAGE_MODES,
    LS_TABLE_COLUMNS,
    MODE_SURVEYS,
    MODES,
    PLOT_INCHES,
    PROTOTYPE_HELD_OUT,
    REDSHIFT,
    SEED,
    SPECTRUM_MODES,
    TABLE_MODES,
    TEXT_VIEW_PARTS,
    TEXT_VIEWS,
    TOKEN_SURVEYS,
    VIEW_COMBINATIONS,
    VIEW_KINDS,
    VIEW_TYPES,
    VIEWS_PER_PART,
    WEMM_DIM,
    SpectrumSurvey,
    artifact,
    save_table,
    stored_table,
)
from alphauniverse.encoding.store import object_ids, observed
from alphauniverse.predictions.build import aion_predictions
from alphauniverse.predictions.build.observations import table_values
from alphauniverse.predictions.store import fitted_basis
from alphauniverse.source import image, predicted_image, samples
from alphauniverse.text_search.text_search import text_model

if TYPE_CHECKING:
    from alphauniverse.build import Build

SAMPLE_WEIGHTS = {mode: 8 if mode in TABLE_MODES else 4 for mode in MODES}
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
VALIDATION = 0.3


def held_out(build: "Build") -> np.ndarray:
    galaxies = np.arange(len(build.source))
    _, validation = train_test_split(galaxies, test_size=VALIDATION, random_state=SEED)
    return galaxies[
        np.isin(galaxies, validation) | np.isin(galaxies, PROTOTYPE_HELD_OUT)
    ]


def training(build: "Build") -> np.ndarray:
    return np.setdiff1d(np.arange(len(build.source)), held_out(build))


def weights(build: "Build", galaxies: np.ndarray) -> np.ndarray:
    columns = []
    for kind, name in VIEW_TYPES:
        if kind == "observed":
            columns.append(observed(build.tokens, MODE_SURVEYS[name])[galaxies])
        elif kind == "sample":
            columns.append(np.full(len(galaxies), SAMPLE_WEIGHTS[name]))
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


def catalog_text(mode: str, values: np.ndarray, rng: np.random.Generator) -> str:
    columns = (
        (REDSHIFT,)
        if mode == REDSHIFT
        else HSC_TABLE_COLUMNS
        if mode == "hsc_table"
        else LS_TABLE_COLUMNS
    )
    precision = rng.choice(PRECISIONS)
    lines = [
        f"{column.partition('-')[0]}: {value:.{precision}g}"
        for column, value in zip(columns, values, strict=True)
        if np.isfinite(value)
    ]
    return "\n".join(rng.permutation(lines))


def realized(
    build: "Build",
    mode: str,
    kind: str,
    galaxies: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> list[PIL.Image.Image] | list[str]:
    if kind == "aion_prediction":
        predicted = build.aion_predictions.prediction(mode, galaxies)
    elif kind == "sample":
        predicted = aion_predictions.sampled(
            build.predictions.take(galaxies), mode, rng, fitted_basis(build.predictions)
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
    return [catalog_text(mode, row, rng) for row in values]


def joined(documents: tuple[PIL.Image.Image | str, ...]) -> list[dict] | str:
    pictures = [found for found in documents if isinstance(found, PIL.Image.Image)]
    text = "\n".join(found for found in documents if isinstance(found, str))
    if not pictures:
        return text
    content = [{"type": "image", "image": picture} for picture in pictures]
    if text:
        content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def combined(
    build: "Build",
    members: tuple[str, ...],
    galaxies: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> list[dict | str]:
    parts = []
    for mode in members:
        kinds = rng.integers(
            ~observed(build.tokens, MODE_SURVEYS[mode])[galaxies], len(VIEW_KINDS)
        )
        member = [None] * len(galaxies)
        for kind in np.unique(kinds):
            chosen = np.flatnonzero(kinds == kind)
            found = realized(build, mode, VIEW_KINDS[kind], galaxies[chosen], rng, pool)
            for position, document in zip(chosen, found):
                member[position] = document
        parts.append(member)
    return [joined(found) for found in zip(*parts)]


def documents(
    build: "Build",
    view_type: tuple[str, str],
    galaxies: np.ndarray,
    rng: np.random.Generator,
    pool: Executor,
) -> list:
    kind, name = view_type
    if kind == "combination":
        return combined(build, VIEW_COMBINATIONS[name], galaxies, rng, pool)
    return realized(build, name, kind, galaxies, rng, pool)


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
    held = held_out(build)
    prototype = np.intersect1d(held, PROTOTYPE_HELD_OUT)
    others = np.setdiff1d(held, prototype)
    chosen = rng.choice(others, HELD_OUT_GALAXIES - len(prototype), replace=False)
    galaxies = np.union1d(prototype, chosen)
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


class TextViews(Protocol):
    """Text views in numbered parts, and the held-out views as part ``None``.

    A part is a table of ``config.TEXT_VIEWS``: each view's galaxy, its type's
    position in ``VIEW_TYPES`` and its WeMM-Embedding embedding.
    """

    def views(self, part: int | None) -> pa.Table: ...

    def save(self, part: int | None, views: pa.Table) -> None: ...


class TextViewFiles:
    """The held-out views, and the parts as one table with one fragment per part."""

    def __init__(self, root: str) -> None:
        self.root = root

    def views(self, part: int | None) -> pa.Table:
        if part is None:
            return stored_table(self.root, "text_views_held_out").to_table()
        return stored_table(self.root, "text_views").get_fragment(part).to_table()

    def save(self, part: int | None, views: pa.Table) -> None:
        if part is None:
            save_table(self.root, "text_views_held_out", views)
        else:
            lance.write_dataset(views, artifact(self.root, "text_views"), mode="append")


def generate_text_views(build: "Build") -> None:
    galaxies = training(build)
    found = weights(build, galaxies)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(PLOTTERS, mp_context=context) as pool:
        build.text_views.save(None, held_out_views(build, pool))
        for index in tqdm(range(TEXT_VIEW_PARTS), desc="text views"):
            build.text_views.save(index, part(build, index, galaxies, found, pool))
