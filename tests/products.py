import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from itertools import batched

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from datasets import Dataset
from huggingface_hub import hf_hub_download
from numpy.typing import ArrayLike
from scipy.special import log_softmax

from alphauniverse import data
from alphauniverse.build import Build
from alphauniverse.config import (
    HSC_TABLE_COLUMNS,
    IMAGE_MODES,
    KEPT,
    LS_TABLE_COLUMNS,
    MODALITY_MODES,
    REDSHIFT,
    REDSHIFT_COLUMNS,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_RANK,
    STORE_COLUMNS,
    TABLE_MODES,
    TOKEN_SURVEYS,
    TOP_CODES,
    store_schema,
)
from alphauniverse.data import Data
from alphauniverse.encoding.store import Cells, CellWriter
from alphauniverse.predictions.artifacts import predictions as predictions_module
from alphauniverse.predictions.artifacts.observations import MAGNITUDE_ERRORS
from alphauniverse.predictions.store import (
    AionPredictions,
    AionPredictionWriter,
    PredictionRows,
    Predictions,
    RecordWriter,
)
from alphauniverse.search import store as search_store
from alphauniverse.search.store import VectorIndex
from alphauniverse.text_search.artifacts.text_projector import TextProjectorWeights
from alphauniverse.text_search.artifacts.text_views import TextViews, ViewWriter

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


class FakeCells(Cells, CellWriter):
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

    def take(self, survey: str, galaxies: ArrayLike) -> pa.Array:
        return self.cells(survey).combine_chunks().take(pa.array(galaxies))

    def batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        table = pa.table(
            {
                name: self.object_ids() if name == "object_id" else self.cells(name)
                for name in columns
            }
        )
        yield from table.combine_chunks().to_batches(max_chunksize=BATCH)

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
OBJECT_IDS = ("object_ids", "")
COLUMN_NAMES = {
    OBJECT_IDS: "object_id",
    **{
        (accessor, survey): f"{survey}_{name}"
        for surveys, fields in (
            (IMAGE_MODES, IMAGE_FIELDS),
            (SPECTRUM_MODES, SPECTRUM_FIELDS),
        )
        for survey in surveys.values()
        for accessor, (name, _) in fields.items()
    },
    **{("table_values", mode): column for mode, (column, _, _) in TABLE_MODES.items()},
}


class ArrayRows(PredictionRows):
    """Predictions of some galaxies held as arrays, keyed by accessor and survey or mode."""

    def __init__(self, fields: dict[tuple[str, str], np.ndarray]) -> None:
        self.fields = fields

    @classmethod
    def from_records(cls, records: list[Predicted]) -> "ArrayRows":
        fields = {
            OBJECT_IDS: np.concatenate([record["object_id"] for record in records])
        }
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
        return cls(fields)

    @property
    def num_rows(self) -> int:
        return len(next(iter(self.fields.values())))

    def taken(self, galaxies: np.ndarray | slice) -> "ArrayRows":
        return ArrayRows({key: value[galaxies] for key, value in self.fields.items()})

    def named(self, columns: Sequence[str]) -> "ArrayRows":
        return ArrayRows(
            {
                key: value
                for key, value in self.fields.items()
                if COLUMN_NAMES[key] in columns
            }
        )

    def slice(self, start: int, length: int) -> "ArrayRows":
        return self.taken(slice(start, start + length))

    def object_ids(self) -> pa.Array:
        return pa.array(self.fields[OBJECT_IDS], pa.string())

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


class FakePredictions(Predictions, RecordWriter):
    """Predictions held as arrays, in batches of ``BATCH`` galaxies."""

    def __init__(self) -> None:
        self.records: list[Predicted] = []
        self.rows: ArrayRows | None = None
        self.bases: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def count(self) -> int:
        return self.rows.num_rows

    def batches(self, columns: Sequence[str]) -> Iterator[ArrayRows]:
        for start in range(0, self.count(), BATCH):
            yield self.rows.named(columns).slice(start, BATCH)

    def take(self, galaxies: ArrayLike, columns: Sequence[str]) -> ArrayRows:
        return self.rows.named(columns).taken(np.asarray(galaxies))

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


class FakeAionPredictions(AionPredictions, AionPredictionWriter):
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


class FakeTextViews(TextViews, ViewWriter):
    def __init__(self) -> None:
        self.parts: list[pa.Table] = []
        self.held: pa.Table | None = None

    def views(self) -> Iterator[pa.Table]:
        yield from self.parts

    def held_out(self) -> pa.Table:
        return self.held

    @contextmanager
    def writer(self) -> Iterator["FakeTextViews"]:
        self.parts = []
        yield self

    def write(self, views: pa.Table) -> None:
        self.parts.append(views)

    def save_held_out(self, views: pa.Table) -> None:
        self.held = views


class FakeTextProjector(TextProjectorWeights):
    def __init__(self) -> None:
        self.saved: dict[str, np.ndarray] = {}

    def weights(self) -> dict[str, np.ndarray]:
        return self.saved

    def save(self, weights: dict[str, np.ndarray]) -> None:
        self.saved = weights


class FakeIndex(VectorIndex):
    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.arrays: dict[str, np.ndarray] = {}
        self.batches: dict[str, list[pa.RecordBatch]] = {}

    def master_menu(self) -> dict[str, np.ndarray]:
        return self.arrays

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        return pa.Table.from_batches(
            [self.batches[modality][cluster] for cluster in sorted(set(clusters))],
            self.schema,
        )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays

    def save_menus(
        self, modality: str, clusters: Iterable[dict[str, np.ndarray]]
    ) -> None:
        self.batches[modality] = [
            pa.record_batch(
                [
                    pa.FixedSizeListArray.from_arrays(
                        columns[field.name].ravel(), field.type.list_size
                    )
                    if pa.types.is_fixed_size_list(field.type)
                    else pa.array(columns[field.name], field.type)
                    for field in self.schema
                ],
                schema=self.schema,
            )
            for columns in clusters
        ]


def every_row(index: VectorIndex, modality: str) -> pa.Table:
    """The rows of all of a modality's clusters."""
    centroids = index.master_menu()[f"{modality}_centroids"]
    return index.menus(modality, range(len(centroids)))


def write_means(index: VectorIndex, means: np.ndarray) -> None:
    """Store mean vectors, galaxies × ``MODALITY_MODES`` × width, in two clusters
    that hold the galaxies out of order."""
    galaxies = np.arange(len(means))
    index.save_master_menu(
        {f"{modality}_centroids": np.zeros((2, 1)) for modality in MODALITY_MODES}
    )
    for position, modality in enumerate(MODALITY_MODES):
        index.save_menus(
            modality,
            [
                {"galaxy": part, "vector": means[part, position].astype(np.float16)}
                for part in (galaxies[1::2], galaxies[::2])
            ],
        )


def fakes(source: Dataset | None = None) -> Build:
    """A build whose every product is an in-memory fake, built from ``source``."""
    return Build(
        FakeCells("tokens"),
        FakeCells("encoded"),
        FakePredictions(),
        FakeAionPredictions(),
        FakeTextViews(),
        FakeTextProjector(),
        FakeIndex(search_store.SLOT_MENU),
        FakeIndex(search_store.WHOLE_MODE_MENU),
        FakeIndex(search_store.TEXT_MENU),
        source,
    )


@contextmanager
def using(found: Build) -> Iterator[Build]:
    """Make the runtime read ``found``'s runtime products in place of ``data()``."""
    fake = Data(
        found.tokens,
        found.predictions,
        found.aion_predictions,
        found.slot_index,
        found.whole_mode_index,
        found.text_index,
    )
    original = data.data
    with pytest.MonkeyPatch.context() as patch:
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] != "alphauniverse":
                continue
            for attribute, value in list(vars(module).items()):
                if value is original:
                    patch.setattr(module, attribute, lambda: fake)
        yield found


def catalog_source(count: int = GALAXIES) -> Dataset:
    """A source with every galaxy's catalog values, ``nan`` for galaxy 0's HSC
    ``a_y``, and its HSC magnitude errors."""
    values = np.arange(count, dtype=np.float64) + 1
    columns = {
        column: values.tolist()
        for column in (
            *LS_TABLE_COLUMNS,
            *HSC_TABLE_COLUMNS,
            *MAGNITUDE_ERRORS.values(),
        )
    }
    columns[HSC_TABLE_COLUMNS[4]] = [np.nan, *values[1:].tolist()]
    return Dataset.from_dict({"galaxy": list(range(count))} | columns)


@cache
def observed_galaxies() -> pa.Table:
    """Galaxies of the source dataset: the first five are in every survey, the
    others in every survey but SDSS."""
    path = hf_hub_download(
        "hanbangwu/alphauniverse-cosmos",
        "data/train-00035-of-00049.parquet",
        repo_type="dataset",
        revision="e250e43c35e63523ee3940c9543302c29ca56437",
    )
    return pq.ParquetFile(path).read_row_group(3).slice(0, 8)


def without(row: dict, *surveys: str) -> dict:
    """A galaxy's row as if ``surveys`` had never observed it."""
    lost = [TOKEN_SURVEYS[survey] for survey in surveys]
    for survey in surveys:
        lost += REDSHIFT_COLUMNS.get(survey, ())
    if "hsc" in surveys:
        lost += [*HSC_TABLE_COLUMNS, *MAGNITUDE_ERRORS.values()]
    return row | dict.fromkeys(lost)


def observed_source(lacking: Sequence[Sequence[str]]) -> Dataset:
    """A source of real galaxies, one for each of ``lacking``, less those surveys."""
    table = observed_galaxies()
    rows = [
        without(row, *surveys)
        for row, surveys in zip(table.slice(0, len(lacking)).to_pylist(), lacking)
    ]
    return Dataset(pa.Table.from_pylist(rows, table.schema.remove_metadata()))


def identifiers(count: int) -> list[str]:
    return [f"galaxy-{galaxy}" for galaxy in range(count)]


def write_tokens(tokens: Cells, coverage: dict[str, list[bool]] = COVERAGE) -> None:
    """Write random tokens, different at every slot of every galaxy."""
    count = len(coverage["ls"])
    rng = np.random.default_rng(0)
    with tokens.writer() as writer:
        writer.write(
            [
                {"object_id": name}
                | {
                    survey: rng.integers(1024, size=TOKEN_COUNTS[survey]).tolist()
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
    store: Predictions,
    count: int,
    predicted: Callable[[int], Predicted] = random_predicted,
) -> list[Predicted]:
    moments = {
        survey: predictions_module.Moments() for survey in predictions_module.SPECTRA
    }
    for galaxy in range(count):
        found = predicted(galaxy)
        for survey, key in predictions_module.SPECTRA.items():
            moments[survey].add(np.exp(found[key]))
    fitted = {survey: moment.basis() for survey, moment in moments.items()}
    store.save_basis(fitted)
    records = [
        predictions_module.record(name, predicted(galaxy), fitted)
        for galaxy, name in enumerate(identifiers(count))
    ]
    with store.writer() as writer:
        for chunk in batched(records, BATCH):
            writer.write(list(chunk))
    return records


def dense(rows: PredictionRows, bases: Predictions, mode: str, kept: int) -> np.ndarray:
    """Every slot's distribution over every code, ``float64``, from the stored
    fields: an image cell's ``kept`` most probable codes, the rest spread evenly."""
    if mode in IMAGE_MODES:
        survey = IMAGE_MODES[mode]
        vocabulary = MODALITY_INFO["tok_image"]["vocab_size"]
        codes = np.concatenate(
            [rows.image_codes(survey), rows.image_query_codes(survey)], axis=-1
        ).astype(np.int64)
        probabilities = np.concatenate(
            [rows.image_probabilities(survey), rows.image_query_probabilities(survey)],
            axis=-1,
        ).astype(np.float64)
        rest = (rows.image_rest if kept == KEPT else rows.image_tails)(survey)
        found = np.repeat(
            (rest.astype(np.float64) / (vocabulary - kept))[..., None],
            vocabulary,
            axis=-1,
        )
        np.put_along_axis(found, codes[..., :kept], probabilities[..., :kept], axis=-1)
        return found
    if mode in SPECTRUM_MODES:
        survey = SPECTRUM_MODES[mode]
        mean, directions = bases.basis(survey)
        coefficients = (
            rows.spectrum_offsets(survey).astype(np.float64)[..., None]
            + rows.spectrum_coefficients(survey).astype(np.float64)
            * rows.spectrum_steps(survey).astype(np.float64)[..., None]
        )
        return mean + coefficients @ directions
    return rows.table_values(mode).astype(np.float64)


def certain(codes: dict[str, np.ndarray]) -> tuple[ArrayRows, FakePredictions]:
    """One galaxy's predictions, certain of each mode's ``codes``, and their basis.

    A spectrum may use at most ``SPECTRUM_TOKEN_RANK`` different codes.
    """
    fields = {}
    fitted = {}
    for mode, survey in IMAGE_MODES.items():
        logits = np.full(
            (len(codes[mode]), MODALITY_INFO["tok_image"]["vocab_size"]),
            -np.inf,
            np.float32,
        )
        logits[np.arange(len(logits)), codes[mode]] = 0
        stored = predictions_module.image_token_codes(logits)
        for accessor, (name, _) in IMAGE_FIELDS.items():
            fields[accessor, survey] = stored[name][None]
    for mode, survey in SPECTRUM_MODES.items():
        vocabulary = MODALITY_INFO["tok_spectrum_desi"]["vocab_size"]
        used = np.unique(codes[mode])
        represented = np.concatenate([used, np.setdiff1d(np.arange(vocabulary), used)])[
            :SPECTRUM_TOKEN_RANK
        ]
        fitted[survey] = np.zeros(vocabulary), np.eye(vocabulary)[represented]
        positions = np.searchsorted(used, codes[mode])
        fields["spectrum_coefficients", survey] = np.eye(
            SPECTRUM_TOKEN_RANK, dtype=np.uint8
        )[positions][None]
        fields["spectrum_offsets", survey] = np.zeros((1, SPECTRUM_SLOTS), np.float32)
        fields["spectrum_steps", survey] = np.ones((1, SPECTRUM_SLOTS), np.float32)
    for mode, (_, _, vocabulary) in TABLE_MODES.items():
        fields["table_values", mode] = np.eye(vocabulary, dtype=np.float32)[
            codes[mode]
        ][None]
    bases = FakePredictions()
    bases.save_basis(fitted)
    return ArrayRows(fields), bases
