import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from itertools import batched

import numpy as np
import pyarrow as pa
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from datasets import Dataset
from numpy.typing import ArrayLike
from scipy.special import log_softmax

from alphauniverse import data
from alphauniverse.build import Build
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
from alphauniverse.data import Data
from alphauniverse.encoding.store import Cells
from alphauniverse.predictions.artifacts import predictions as predictions_module
from alphauniverse.predictions.artifacts.observations import MAGNITUDE_ERRORS
from alphauniverse.predictions.store import Predictions
from alphauniverse.search import store as search_store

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
COLUMN_NAMES = {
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

    def named(self, columns: Sequence[str]) -> "ArrayRows":
        return ArrayRows(
            {
                (accessor, key): value
                for (accessor, key), value in self.fields.items()
                if COLUMN_NAMES[accessor, key] in columns
            },
            self.ids,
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


class FakeTextViews:
    def __init__(self) -> None:
        self.parts: list[pa.Table] = []
        self.held: pa.Table | None = None

    def views(self) -> Iterator[pa.Table]:
        yield from self.parts

    def held_out(self) -> pa.Table:
        return self.held

    def append(self, views: pa.Table) -> None:
        self.parts.append(views)

    def save_held_out(self, views: pa.Table) -> None:
        self.held = views


class FakeTextProjector:
    def __init__(self) -> None:
        self.saved: dict[str, np.ndarray] = {}

    def weights(self) -> dict[str, np.ndarray]:
        return self.saved

    def save(self, weights: dict[str, np.ndarray]) -> None:
        self.saved = weights


class FakeIndex:
    def __init__(self, schema: pa.Schema) -> None:
        self.schema = schema
        self.arrays: dict[str, np.ndarray] = {}
        self.batches: dict[str, list[pa.RecordBatch]] = {}

    def master_menu(self) -> dict[str, np.ndarray]:
        return self.arrays

    def menus(self, modality: str, clusters: list[int]) -> pa.Table:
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
            search_store.menu_batch(self.schema, columns) for columns in clusters
        ]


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
        forget()
        try:
            yield found
        finally:
            forget()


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


def identifiers(count: int) -> list[str]:
    return [f"galaxy-{galaxy}" for galaxy in range(count)]


def write_tokens(tokens: Cells, coverage: dict[str, list[bool]] = COVERAGE) -> None:
    count = len(coverage["ls"])
    with tokens.writer() as writer:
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
