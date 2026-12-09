import math
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
from itertools import accumulate
from threading import Lock
from typing import Annotated, NamedTuple, Self, get_args

import numpy as np
import pyarrow as pa
import torch
from aion.modalities import DESISpectrum, LegacySurveyImage
from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphauniverse.config import (
    IMAGE_MODES,
    MODE_SURVEYS,
    MODES,
    N_TABLE_VALUES,
    OBSERVATIONS,
    PROBABILITY_FLOOR,
    SALIENCY_SAMPLE,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_FLOOR,
    TABLE_MODES,
    WIDTHS,
    GalaxyIndex,
    ModeName,
    TokenMode,
)
from alphauniverse.data import data
from alphauniverse.encoding.store import observed
from alphauniverse.predictions.store import (
    PredictionRows,
    dense_image_tokens,
    distributions,
    fitted_basis,
    spectrum_token_coefficients,
    top_image_tokens,
)

OBSERVED_IN = {
    mode: survey for mode, survey in MODE_SURVEYS.items() if survey in OBSERVATIONS
}
TABLE_SLOTS = tuple(
    (mode, slot) for mode, (_, count, _) in TABLE_MODES.items() for slot in range(count)
)

OFFSETS = {
    mode: end - WIDTHS[mode]
    for mode, end in zip(MODES, accumulate(WIDTHS.values()), strict=True)
}
WIDTH = sum(WIDTHS.values())
AGREEMENT_GALAXIES = 8
BATCH = 256
CHUNK = 16
BLOCK = 8192
BUILDING = Lock()
THREADS = pa.cpu_count()

ImageTokens = Annotated[
    tuple[Annotated[int, Field(ge=0, lt=LegacySurveyImage.num_tokens)], ...],
    Field(max_length=LegacySurveyImage.num_tokens),
]
SpectrumTokens = Annotated[
    tuple[Annotated[int, Field(ge=0, lt=DESISpectrum.num_tokens - 1)], ...],
    Field(max_length=DESISpectrum.num_tokens - 1),
]


Matches = Annotated[int, Field(ge=1, le=128)]


class Selection(BaseModel):
    model_config = ConfigDict(frozen=True)

    galaxy: GalaxyIndex
    ls_image: ImageTokens = ()
    hsc_image: ImageTokens = ()
    desi_spectrum: SpectrumTokens = ()
    sdss_spectrum: SpectrumTokens = ()
    table_values: Annotated[
        tuple[Annotated[int, Field(ge=0, lt=N_TABLE_VALUES)], ...],
        Field(max_length=N_TABLE_VALUES),
    ] = ()
    anywhere: Annotated[
        tuple[TokenMode, ...], Field(max_length=len(get_args(TokenMode)))
    ] = ()

    @model_validator(mode="after")
    def selects_slots(self) -> Self:
        selected = selection(self)
        if not selected:
            raise ValueError(
                "select at least one image token, spectrum token or table value"
            )
        if missing := set(self.anywhere) - selected.keys():
            raise ValueError(
                f"no selection in position-independent {', '.join(sorted(missing))}"
            )
        return self


class Query(Selection):
    observed_only: bool = False
    matches: Matches = 32


class ModeQuery(BaseModel):
    galaxy: GalaxyIndex
    modes: Annotated[frozenset[ModeName], Field(min_length=1)]
    observed_only: bool = False
    matches: Matches = 32


class Agreements(NamedTuple):
    values: np.ndarray
    spread: np.ndarray
    totals: np.ndarray


def selection(query: Selection) -> dict[str, np.ndarray]:
    selected = {mode: getattr(query, mode) for mode in (*IMAGE_MODES, *SPECTRUM_MODES)}
    for table_value in query.table_values:
        mode, slot = TABLE_SLOTS[table_value]
        selected[mode] = (*selected.get(mode, ()), slot)
    return {mode: np.unique(slots) for mode, slots in selected.items() if len(slots)}


def image_token_overlaps(
    query: np.ndarray,
    codes: np.ndarray,
    probabilities: np.ndarray,
    spread: np.ndarray,
) -> np.ndarray:
    flat = query.ravel()
    offsets = np.arange(len(query))[:, None] * query.shape[-1]
    totals = query.sum(axis=-1)
    overlaps = np.empty(codes.shape[:-1], np.float32)
    step = max(1, BLOCK // len(codes))
    for start in range(0, len(query), step):
        block = slice(start, start + step)
        weights = probabilities[:, block] - spread[:, block, None]
        at_codes = np.take(flat, codes[:, block] + offsets[block])
        overlaps[:, block] = (
            np.einsum("gsk,gsk->gs", weights, at_codes)
            + spread[:, block] * totals[block]
        )
    return overlaps


def spectrum_token_overlaps(
    rows: PredictionRows, survey: str, slots: slice | np.ndarray, query: np.ndarray
) -> np.ndarray:
    _, _, mean_square, projected_mean = fitted_basis(data().predictions)[survey]
    weights = projected_mean + query
    quantized = rows.spectrum_coefficients(survey)[:, slots]
    overlaps = (
        mean_square
        + np.einsum("...r,r->...", query, projected_mean)
        + rows.spectrum_offsets(survey)[:, slots] * weights.sum(axis=-1)
        + rows.spectrum_steps(survey)[:, slots]
        * np.einsum("...r,...r->...", quantized, weights)
    )
    return np.maximum(overlaps, SPECTRUM_TOKEN_FLOOR)


def table_value_overlaps(
    gallery: np.ndarray, slots: slice | np.ndarray, query: np.ndarray
) -> np.ndarray:
    overlaps = np.empty((len(gallery), len(query)), np.float32)
    for index, slot in enumerate(np.arange(gallery.shape[1])[slots]):
        overlaps[:, index] = gallery[:, slot] @ query[index]
    return overlaps


def query_forms(
    own: PredictionRows, selected: dict[str, np.ndarray | slice]
) -> dict[str, np.ndarray]:
    forms = {}
    for mode, slots in selected.items():
        if mode in IMAGE_MODES:
            forms[mode] = dense_image_tokens(own, IMAGE_MODES[mode], slots)[0]
        elif mode in SPECTRUM_MODES:
            forms[mode] = spectrum_token_coefficients(own, SPECTRUM_MODES[mode], slots)[
                0
            ]
        else:
            forms[mode] = own.table_values(mode)[0, slots]
    return forms


def galaxy_forms(galaxy: int) -> dict[str, np.ndarray]:
    return query_forms(
        data().predictions.take([galaxy]), dict.fromkeys(MODES, slice(None))
    )


def log_overlaps(
    rows: PredictionRows, mode: str, slots: np.ndarray | slice, form: np.ndarray
) -> np.ndarray:
    if mode in IMAGE_MODES:
        overlaps = image_token_overlaps(
            form, *top_image_tokens(rows, IMAGE_MODES[mode], slots)
        )
    elif mode in SPECTRUM_MODES:
        overlaps = spectrum_token_overlaps(rows, SPECTRUM_MODES[mode], slots, form)
    else:
        overlaps = table_value_overlaps(rows.table_values(mode), slots, form)
    return np.log(np.maximum(overlaps, PROBABILITY_FLOOR, out=overlaps))


def cross_overlaps(
    rows: PredictionRows, mode: str, form: np.ndarray
) -> Iterator[tuple[slice, np.ndarray]]:
    if mode in IMAGE_MODES:
        codes, probabilities, spread = top_image_tokens(
            rows, IMAGE_MODES[mode], slice(None)
        )
        indices = torch.from_numpy(codes.astype(np.int64))
        weights = torch.from_numpy(probabilities - spread[..., None])
        spread = torch.from_numpy(spread)
        table = torch.from_numpy(np.ascontiguousarray(form.T))
        totals = torch.from_numpy(form.sum(axis=-1))
        for start in range(0, rows.num_rows, CHUNK):
            chunk = slice(start, start + CHUNK)
            overlaps = torch.nn.functional.embedding_bag(
                indices[chunk].flatten(0, 1),
                table,
                per_sample_weights=weights[chunk].flatten(0, 1),
                mode="sum",
            ).view(-1, LegacySurveyImage.num_tokens, len(form))
            yield chunk, overlaps.addcmul_(spread[chunk, :, None], totals).numpy()
        return
    survey = SPECTRUM_MODES[mode]
    _, _, mean_square, projected_mean = fitted_basis(data().predictions)[survey]
    quantized = rows.spectrum_coefficients(survey)
    offsets = rows.spectrum_offsets(survey)[..., None]
    steps = rows.spectrum_steps(survey)[..., None]
    weights = projected_mean + form
    base = mean_square + np.einsum("br,r->b", form, projected_mean)
    totals = weights.sum(axis=-1)
    for start in range(0, rows.num_rows, CHUNK):
        chunk = slice(start, start + CHUNK)
        overlaps = quantized[chunk].astype(np.float32) @ weights.T
        overlaps *= steps[chunk]
        overlaps += offsets[chunk] * totals
        overlaps += base
        yield chunk, np.maximum(overlaps, SPECTRUM_TOKEN_FLOOR, out=overlaps)


def threaded(
    compute: Callable[[PredictionRows], np.ndarray], batches: list[PredictionRows]
) -> np.ndarray:
    with ThreadPoolExecutor(THREADS) as pool:
        return np.concatenate(list(pool.map(compute, batches)))


def slices(rows: PredictionRows) -> list[PredictionRows]:
    size = math.ceil(rows.num_rows / THREADS)
    return [rows.slice(start, size) for start in range(0, rows.num_rows, size)]


def best_log_overlaps(rows: PredictionRows, mode: str, form: np.ndarray) -> np.ndarray:
    best = np.empty((rows.num_rows, len(form)))
    for chunk, overlaps in cross_overlaps(rows, mode, form):
        best[chunk] = overlaps.max(axis=1)
    return np.log(np.maximum(best, PROBABILITY_FLOOR, out=best))


def basket_maps(
    galaxy: int,
    rows: PredictionRows,
    selected: dict[str, np.ndarray],
    peaks: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    shown, positions = {}, {}
    for mode, form in query_forms(data().predictions.take([galaxy]), selected).items():
        scale = np.exp(-peaks[mode])
        shown[mode] = np.empty((rows.num_rows, WIDTHS[mode]), np.float32)
        positions[mode] = np.empty((rows.num_rows, len(form)), np.int32)
        for chunk, overlaps in cross_overlaps(rows, mode, form):
            shown[mode][chunk] = (overlaps * scale).max(axis=-1)
            positions[mode][chunk] = overlaps.argmax(axis=1)
    return shown, positions


def slot_peaks(forms: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [
            np.log(
                distributions(mode, forms[mode], fitted_basis(data().predictions)).max(
                    axis=-1
                )
            )
            for mode in MODES
        ]
    )


@lru_cache(maxsize=AGREEMENT_GALAXIES)
def agreements(galaxy: int) -> Agreements:
    with BUILDING:
        return built(galaxy)


def agreement_rows(rows: PredictionRows, forms: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [log_overlaps(rows, mode, slice(None), forms[mode]) for mode in MODES], axis=1
    )


def built(galaxy: int) -> Agreements:
    compute = partial(agreement_rows, forms=galaxy_forms(galaxy))
    values = np.concatenate(
        [threaded(compute, slices(rows)) for rows in data().predictions.batches()]
    )
    others = np.arange(len(values)) != galaxy
    means = (values.sum(axis=0, dtype=np.float64) - values[galaxy]) / others.sum()
    squares = np.zeros(WIDTH)
    for start in range(0, len(values), BATCH):
        block = values[start : start + BATCH].astype(np.float64) - means
        squares += (block[others[start : start + BATCH]] ** 2).sum(axis=0)
    return Agreements(
        values, np.sqrt(squares / others.sum()), values.sum(axis=1, dtype=np.float64)
    )


def products(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = np.zeros((values.shape[1], weights.shape[1]))
    for start in range(0, len(values), BATCH):
        stop = start + BATCH
        total += values[start:stop].astype(np.float64).T @ weights[start:stop]
    return total


def selected_peaks(
    peaks: np.ndarray, selected: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    return {mode: peaks[OFFSETS[mode] + slots] for mode, slots in selected.items()}


def columns(selected: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([OFFSETS[mode] + slots for mode, slots in selected.items()])


def by_mode(values: np.ndarray) -> dict[str, np.ndarray]:
    table = OFFSETS[next(iter(TABLE_MODES))]
    return {
        mode: values[..., OFFSETS[mode] : OFFSETS[mode] + WIDTHS[mode]]
        for mode in (*IMAGE_MODES, *SPECTRUM_MODES)
    } | {"table_values": values[..., table:]}


def maps(
    forms: dict[str, np.ndarray], peaks: np.ndarray, rows: PredictionRows
) -> dict[str, np.ndarray]:
    return by_mode(np.exp(agreement_rows(rows, forms) - peaks))


def saliency(query: Selection) -> np.ndarray:
    if query.anywhere:
        found = sampled(query.galaxy, frozenset(query.anywhere))
        others = np.ones(len(found.values), bool)
    else:
        found = agreements(query.galaxy)
        others = np.arange(len(found.values)) != query.galaxy
    return partial_correlations(
        found.values, found.spread, found.totals, columns(selection(query)), others
    )


def saliency_sample(galaxy: int) -> np.ndarray:
    others = np.delete(np.arange(data().predictions.count()), galaxy)
    return np.random.default_rng(galaxy).choice(
        others, min(SALIENCY_SAMPLE, len(others)), replace=False
    )


@lru_cache(maxsize=AGREEMENT_GALAXIES)
def sampled(galaxy: int, anywhere: frozenset[str]) -> Agreements:
    with BUILDING:
        forms = galaxy_forms(galaxy)
        parts = slices(data().predictions.take(saliency_sample(galaxy)))
        values = threaded(partial(agreement_rows, forms=forms), parts).astype(
            np.float64
        )
        for mode in anywhere:
            values[:, OFFSETS[mode] : OFFSETS[mode] + WIDTHS[mode]] = threaded(
                partial(best_log_overlaps, mode=mode, form=forms[mode]), parts
            )
        return Agreements(values, values.std(axis=0), values.sum(axis=1))


def partial_correlations(
    values: np.ndarray,
    spread: np.ndarray,
    totals: np.ndarray,
    chosen: np.ndarray,
    others: np.ndarray,
) -> np.ndarray:
    count = others.sum()
    score = values[:, chosen].sum(axis=1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        control = (totals - score) / (WIDTH - len(chosen))
        targets = np.c_[score, control]
        targets = np.where(others[:, None], targets - targets[others].mean(axis=0), 0)
        spreads = np.sqrt((targets**2).sum(axis=0) / count)
        covariances = products(values, targets).T
        with_score, with_control = covariances / (count * spread * spreads[:, None])
        between = targets[:, 0] @ targets[:, 1] / (count * spreads.prod())
        partial = (with_score - with_control * between) / np.sqrt(
            (1 - with_control**2) * (1 - between**2)
        )
    return np.clip(np.nan_to_num(partial, nan=0), -1, 1).astype(np.float32)


def predicted(modes: Iterable[str], galaxies: np.ndarray) -> list[list[str]]:
    needed = {OBSERVED_IN[mode] for mode in modes if mode in OBSERVED_IN}
    return [
        [
            column
            for column in OBSERVATIONS
            if column in needed and not observed(data().tokens, column)[galaxy]
        ]
        for galaxy in galaxies.tolist()
    ]


def ranked(
    scored: np.ndarray, galaxy: int, matches: int, required: Iterable[str]
) -> np.ndarray:
    order = np.argsort(-scored, kind="stable")
    kept = order != galaxy
    for column in {OBSERVED_IN[mode] for mode in required}:
        kept &= observed(data().tokens, column)[order]
    return np.concatenate(([galaxy], order[kept][:matches]))
