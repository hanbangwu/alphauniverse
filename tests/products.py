import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import batched
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from numpy.typing import ArrayLike
from scipy.special import log_softmax

from alphauniverse.config import (
    HSC_TABLE_COLUMNS,
    IMAGE_MODES,
    KEPT,
    LS_TABLE_COLUMNS,
    REDSHIFT,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_RANK,
    STORE_COLUMNS,
    TABLE_MODES,
    TOP_CODES,
    store_schema,
)
from alphauniverse.encoding import store as encoding_store
from alphauniverse.predictions import store as predictions_store
from alphauniverse.predictions import whole_mode
from alphauniverse.predictions.build import embeddings, grams
from alphauniverse.predictions.build import predictions as predictions_module
from alphauniverse.search import store as search_store
from alphauniverse.text_search import text_search
from alphauniverse.text_search.build import text_regression, text_views

Predicted = dict[str, np.ndarray]

TOKEN_COUNTS = {
    "ls": LegacySurveyImage.num_tokens + len(LS_TABLE_COLUMNS),
    "hsc": LegacySurveyImage.num_tokens + len(HSC_TABLE_COLUMNS),
    "desi": DESISpectrum.num_tokens,
    "sdss": DESISpectrum.num_tokens,
    REDSHIFT: 1,
}
COVERAGE = {
    "ls": [True, True, True, True, True, True],
    "hsc": [True, False, True, False, True, False],
    "desi": [True, False, False, True, False, False],
    "sdss": [True, False, False, False, True, False],
    REDSHIFT: [True, False, False, True, True, False],
}
GALAXIES = len(COVERAGE["ls"])
BATCH = 4


def forget() -> None:
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] != "alphauniverse":
            continue
        for value in vars(module).values():
            if getattr(value, "__module__", None) == name and hasattr(
                value, "cache_clear"
            ):
                value.cache_clear()


class FakeCells:
    """A store of cells held as Python lists."""

    def __init__(self, role: str) -> None:
        self.type = store_schema(role).field(STORE_COLUMNS[0]).type
        self.rows: list[dict] = []

    def count(self) -> int:
        return len(self.rows)

    def object_ids(self) -> pa.Array:
        return pa.array([row["object_id"] for row in self.rows], pa.string())

    def cells(self, survey: str) -> pa.ChunkedArray:
        return pa.chunked_array(
            [pa.array([row.get(survey) for row in self.rows], self.type)]
        )

    @contextmanager
    def writer(self) -> Iterator["FakeCells"]:
        self.rows = []
        yield self

    def write(self, rows: list[dict]) -> None:
        self.rows.extend(rows)


SPECTRUM_SLOTS = DESISpectrum.num_tokens - 1
IMAGE_FIELDS = {
    "image_codes": ("codes", KEPT),
    "image_probabilities": ("probabilities", KEPT),
    "image_rest": ("rest", None),
    "image_query_codes": ("query_codes", TOP_CODES - KEPT),
    "image_query_probabilities": ("query_probabilities", TOP_CODES - KEPT),
    "image_tails": ("tails", None),
}
SPECTRUM_FIELDS = {
    "spectrum_coefficients": ("coefficients", SPECTRUM_TOKEN_RANK),
    "spectrum_offsets": ("offsets", None),
    "spectrum_steps": ("steps", None),
}


class ArrayRows:
    """Predictions of some galaxies held as arrays, keyed by accessor and survey or mode."""

    def __init__(self, fields: dict[tuple[str, str], np.ndarray], ids: np.ndarray):
        self.fields, self.ids = fields, ids

    @classmethod
    def from_records(cls, records: list[Predicted]) -> "ArrayRows":
        fields = {}
        for survey in IMAGE_MODES.values():
            for accessor, (name, width) in IMAGE_FIELDS.items():
                shape = (LegacySurveyImage.num_tokens,) + ((width,) if width else ())
                fields[accessor, survey] = np.stack(
                    [record[f"{survey}_{name}"].reshape(shape) for record in records]
                )
        for survey in SPECTRUM_MODES.values():
            for accessor, (name, width) in SPECTRUM_FIELDS.items():
                shape = (SPECTRUM_SLOTS,) + ((width,) if width else ())
                fields[accessor, survey] = np.stack(
                    [record[f"{survey}_{name}"].reshape(shape) for record in records]
                )
        for mode, (column, count, vocabulary) in TABLE_MODES.items():
            fields["table_values", mode] = np.stack(
                [record[column].reshape(count, vocabulary) for record in records]
            )
        ids = np.concatenate([record["object_id"] for record in records])
        return cls(fields, ids)

    @property
    def num_rows(self) -> int:
        return len(self.ids)

    def taken(self, galaxies: np.ndarray | slice) -> "ArrayRows":
        return ArrayRows(
            {key: value[galaxies] for key, value in self.fields.items()},
            self.ids[galaxies],
        )

    def slice(self, start: int, length: int) -> "ArrayRows":
        return self.taken(slice(start, start + length))

    def object_ids(self) -> pa.Array:
        return pa.array(self.ids, pa.string())

    def image_codes(self, survey: str) -> np.ndarray:
        return self.fields["image_codes", survey]

    def image_probabilities(self, survey: str) -> np.ndarray:
        return self.fields["image_probabilities", survey]

    def image_rest(self, survey: str) -> np.ndarray:
        return self.fields["image_rest", survey]

    def image_query_codes(self, survey: str) -> np.ndarray:
        return self.fields["image_query_codes", survey]

    def image_query_probabilities(self, survey: str) -> np.ndarray:
        return self.fields["image_query_probabilities", survey]

    def image_tails(self, survey: str) -> np.ndarray:
        return self.fields["image_tails", survey]

    def spectrum_coefficients(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_coefficients", survey]

    def spectrum_offsets(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_offsets", survey]

    def spectrum_steps(self, survey: str) -> np.ndarray:
        return self.fields["spectrum_steps", survey]

    def table_values(self, mode: str) -> np.ndarray:
        return self.fields["table_values", mode]


class FakePredictions:
    """Predictions held as arrays, in batches of ``BATCH`` galaxies."""

    def __init__(self) -> None:
        self.records: list[Predicted] = []
        self.rows: ArrayRows | None = None
        self.bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def count(self) -> int:
        return self.rows.num_rows

    def batches(self) -> list[ArrayRows]:
        return [
            self.rows.slice(start, BATCH) for start in range(0, self.count(), BATCH)
        ]

    def take(self, galaxies: ArrayLike) -> ArrayRows:
        return self.rows.taken(np.asarray(galaxies))

    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        return self.bases[survey]

    @contextmanager
    def writer(self) -> Iterator["FakePredictions"]:
        self.records = []
        yield self
        self.rows = ArrayRows.from_records(self.records)

    def write(self, records: list[Predicted]) -> None:
        self.records.extend(records)

    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        self.bases = fitted


class FakeAionPredictions:
    def __init__(self) -> None:
        self.values: dict[str, list[np.ndarray]] = {}

    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        return np.concatenate(self.values[mode])[np.asarray(galaxies)]

    @contextmanager
    def writer(self) -> Iterator["FakeAionPredictions"]:
        self.values = {}
        yield self

    def write(self, object_ids: pa.Array, found: dict[str, np.ndarray]) -> None:
        for mode, values in found.items():
            self.values.setdefault(mode, []).append(values.astype(np.float32))


class FakeGrams:
    def __init__(self) -> None:
        self.grams: dict[str, np.ndarray] = {}

    def gram(self, name: str) -> np.ndarray:
        return self.grams[name]

    def save(self, name: str, gram: np.ndarray) -> None:
        self.grams[name] = gram


class FakeTokenEmbeddings:
    def __init__(self) -> None:
        self.saved: dict[str, dict[str, np.ndarray]] = {}

    def parts(self, name: str) -> dict[str, np.ndarray]:
        return self.saved[name]

    def save(self, name: str, parts: dict[str, np.ndarray]) -> None:
        self.saved[name] = parts


class FakeTokenSearch:
    def __init__(self) -> None:
        self.saved: dict[str, dict[str, np.ndarray]] = {}
        self.object_ids: dict[str, pa.Array] = {}

    def parts(self, name: str) -> dict[str, np.ndarray]:
        return self.saved[name]

    def save(self, name: str, object_ids: pa.Array, parts: dict[str, np.ndarray]):
        self.object_ids[name], self.saved[name] = object_ids, parts


class FakeJointEmbedding:
    def __init__(self) -> None:
        self.object_ids: pa.Array | None = None
        self.saved: np.ndarray | None = None

    def embedding(self) -> np.ndarray:
        return self.saved

    def save(self, object_ids: pa.Array, embedding: np.ndarray) -> None:
        self.object_ids, self.saved = object_ids, embedding


class FakeTextViews:
    def __init__(self) -> None:
        self.parts: dict[int | None, pa.Table] = {}

    def exists(self, part: int | None) -> bool:
        return part in self.parts

    def views(self, part: int | None) -> pa.Table:
        return self.parts[part]

    def save(self, part: int | None, views: pa.Table) -> None:
        self.parts[part] = views


class FakeTextRegression:
    def __init__(self) -> None:
        self.saved: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] = ({}, {})

    def bases(self) -> dict[str, np.ndarray]:
        return self.saved[0]

    def weights(self) -> dict[str, np.ndarray]:
        return self.saved[1]

    def save(self, bases: dict[str, np.ndarray], weights: dict[str, np.ndarray]):
        self.saved = bases, weights


class FakeTextVectors:
    def __init__(self) -> None:
        self.object_ids: pa.Array | None = None
        self.saved: np.ndarray | None = None
        self.mean: np.ndarray | None = None

    def vectors(self) -> np.ndarray:
        return self.saved

    def query_mean(self) -> np.ndarray:
        return self.mean

    def save_vectors(self, object_ids: pa.Array, vectors: np.ndarray) -> None:
        self.object_ids, self.saved = object_ids, vectors

    def save_query_mean(self, mean: np.ndarray) -> None:
        self.mean = mean


class FakeSlotIndex:
    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self.batches: dict[str, list[pa.RecordBatch]] = {}

    def master_menu(self) -> dict[str, np.ndarray]:
        return self.arrays

    def menus(self, modality: str, clusters: list[int]) -> pa.Table:
        return pa.Table.from_batches(
            [self.batches[modality][cluster] for cluster in clusters],
            search_store.SLOT_MENU,
        )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays

    @contextmanager
    def menu_writer(self, modality: str) -> Iterator[search_store.MenuBatches]:
        self.batches[modality] = []
        yield search_store.MenuBatches(
            SimpleNamespace(write_batch=self.batches[modality].append)
        )


class Fakes(NamedTuple):
    tokens: FakeCells
    encoded: FakeCells
    predictions: FakePredictions
    aion_predictions: FakeAionPredictions
    grams: FakeGrams
    token_embeddings: FakeTokenEmbeddings
    token_search: FakeTokenSearch
    joint_embedding: FakeJointEmbedding
    text_views: FakeTextViews
    text_regression: FakeTextRegression
    text_vectors: FakeTextVectors
    slot_index: FakeSlotIndex


def stores() -> Fakes:
    return Fakes(
        tokens=encoding_store.TOKENS_STORE,
        encoded=encoding_store.ENCODED_STORE,
        predictions=predictions_store.PREDICTIONS_STORE,
        aion_predictions=predictions_store.AION_PREDICTIONS_STORE,
        grams=grams.GRAMS_STORE,
        token_embeddings=embeddings.TOKEN_EMBEDDINGS_STORE,
        token_search=whole_mode.TOKEN_SEARCH_STORE,
        joint_embedding=embeddings.JOINT_EMBEDDING_STORE,
        text_views=text_views.TEXT_VIEWS_STORE,
        text_regression=text_regression.TEXT_REGRESSION_STORE,
        text_vectors=text_search.TEXT_VECTORS_STORE,
        slot_index=search_store.SLOT_INDEX_STORE,
    )


def fakes() -> Fakes:
    return Fakes(
        FakeCells("tokens"),
        FakeCells("encoded"),
        FakePredictions(),
        FakeAionPredictions(),
        FakeGrams(),
        FakeTokenEmbeddings(),
        FakeTokenSearch(),
        FakeJointEmbedding(),
        FakeTextViews(),
        FakeTextRegression(),
        FakeTextVectors(),
        FakeSlotIndex(),
    )


@contextmanager
def using(found: Fakes) -> Iterator[Fakes]:
    """Replace every binding of each stored product's file implementation with a fake."""
    replacements = {id(real): fake for real, fake in zip(stores(), found, strict=True)}
    with pytest.MonkeyPatch.context() as patch:
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] != "alphauniverse":
                continue
            for attribute, value in list(vars(module).items()):
                if id(value) in replacements:
                    patch.setattr(module, attribute, replacements[id(value)])
        forget()
        try:
            yield found
        finally:
            forget()


def identifiers(count: int) -> list[str]:
    return [f"galaxy-{galaxy}" for galaxy in range(count)]


def write_tokens(coverage: dict[str, list[bool]] = COVERAGE) -> None:
    count = len(coverage["ls"])
    with encoding_store.TOKENS_STORE.writer() as writer:
        writer.write(
            [
                {"object_id": name}
                | {
                    survey: [0] * TOKEN_COUNTS[survey]
                    if coverage[survey][galaxy]
                    else None
                    for survey in STORE_COLUMNS
                }
                for galaxy, name in enumerate(identifiers(count))
            ]
        )


def random_predicted(galaxy: int) -> Predicted:
    rng = np.random.default_rng(galaxy)
    return {
        key: log_softmax(
            3 * rng.standard_normal((len(positions), MODALITY_INFO[key]["vocab_size"])),
            axis=-1,
        ).astype(np.float32)
        for key, positions in predictions_module.TARGETS.items()
    }


def write_predictions(
    count: int, predicted: Callable[[int], Predicted] = random_predicted
) -> list[Predicted]:
    moments = {
        survey: predictions_module.Moments() for survey in predictions_module.SPECTRA
    }
    for galaxy in range(count):
        found = predicted(galaxy)
        for survey, key in predictions_module.SPECTRA.items():
            moments[survey].add(np.exp(found[key]))
    fitted = {survey: moment.basis() for survey, moment in moments.items()}
    predictions_store.PREDICTIONS_STORE.save_basis(fitted)
    records = [
        predictions_module.record(name, predicted(galaxy), fitted)
        for galaxy, name in enumerate(identifiers(count))
    ]
    with predictions_store.PREDICTIONS_STORE.writer() as writer:
        for chunk in batched(records, BATCH):
            writer.write(list(chunk))
    return records
