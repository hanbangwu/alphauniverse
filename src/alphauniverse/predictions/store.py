from abc import abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import cache, cached_property
from typing import Protocol

import lance
import numpy as np
import pyarrow as pa
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from numpy.typing import ArrayLike

from alphauniverse.config import (
    KEPT,
    MODES,
    PREDICTION_BATCH,
    PREDICTIONS,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_RANK,
    TABLE_MODES,
    TOP_CODES,
    FragmentWriter,
    load_arrays,
    save_arrays,
    stored_table,
    table_writer,
    tensor,
    tensor_array,
)


class PredictionRows(Protocol):
    """Some galaxies' stored predictions, as stored.

    Image cells hold the ``KEPT`` most probable codes, their probabilities and
    the probability left over (``rest``); the query fields hold the next
    ``TOP_CODES - KEPT`` codes and the probability outside all ``TOP_CODES``
    (``tails``). A spectrum token holds ``SPECTRUM_TOKEN_RANK`` ``uint8``
    coefficients over the survey's basis, to scale by ``steps`` and shift by
    ``offsets``. Arrays lead with the galaxy, then the slot.
    """

    @property
    @abstractmethod
    def num_rows(self) -> int:
        """The number of galaxies."""

    @abstractmethod
    def slice(self, start: int, length: int) -> "PredictionRows":
        """The ``length`` galaxies from ``start`` onward."""

    @abstractmethod
    def object_ids(self) -> pa.Array:
        """Each galaxy's Legacy Survey ``object_id``."""

    @abstractmethod
    def image_codes(self, survey: str) -> np.ndarray:
        """Each cell's ``KEPT`` most probable codes, most probable first."""

    @abstractmethod
    def image_probabilities(self, survey: str) -> np.ndarray:
        """The probabilities of ``image_codes``."""

    @abstractmethod
    def image_rest(self, survey: str) -> np.ndarray:
        """Each cell's probability outside ``image_codes``."""

    @abstractmethod
    def image_query_codes(self, survey: str) -> np.ndarray:
        """Each cell's next ``TOP_CODES - KEPT`` codes, most probable first."""

    @abstractmethod
    def image_query_probabilities(self, survey: str) -> np.ndarray:
        """The probabilities of ``image_query_codes``."""

    @abstractmethod
    def image_tails(self, survey: str) -> np.ndarray:
        """Each cell's probability outside all ``TOP_CODES`` codes."""

    @abstractmethod
    def spectrum_coefficients(self, survey: str) -> np.ndarray:
        """Each token's quantized coefficients over the survey's basis."""

    @abstractmethod
    def spectrum_offsets(self, survey: str) -> np.ndarray:
        """What to add to each token's scaled coefficients."""

    @abstractmethod
    def spectrum_steps(self, survey: str) -> np.ndarray:
        """What to multiply each token's coefficients by."""

    @abstractmethod
    def table_values(self, mode: str) -> np.ndarray:
        """A catalog mode's value distributions, one per column of the mode."""


class RecordWriter(Protocol):
    @abstractmethod
    def write(self, records: list[dict[str, np.ndarray]]) -> None:
        """Append galaxies' records, as :meth:`Predictions.writer` describes them."""


class Predictions(Protocol):
    """AION's stored predictions for every galaxy, in ``tokens`` order."""

    @abstractmethod
    def count(self) -> int:
        """The number of galaxies."""

    @abstractmethod
    def batches(self, columns: Sequence[str]) -> Iterator[PredictionRows]:
        """Every galaxy's ``columns`` of ``config.PREDICTIONS``, in batches of
        ``config.PREDICTION_BATCH``, read as iterated.

        ``config.QUERY_COLUMNS`` names the columns that hold a mode's predictions
        in full, and ``config.MATCH_COLUMNS`` those a match is compared by.
        """

    @abstractmethod
    def take(self, galaxies: ArrayLike, columns: Sequence[str]) -> PredictionRows:
        """The galaxies' ``columns``, named as for ``batches``, in the order given."""

    @abstractmethod
    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        """A spectrum survey's mean distribution and its basis directions."""

    @abstractmethod
    def writer(self) -> AbstractContextManager[RecordWriter]:
        """Write the predictions, a list of per-galaxy records at a time.

        A record maps each field of ``config.PREDICTIONS`` to its values.
        """

    @abstractmethod
    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        """Write each spectrum survey's mean distribution and basis directions."""


class ArrowRows:
    def __init__(self, source: pa.Table | pa.RecordBatch) -> None:
        self.source = source

    @property
    def num_rows(self) -> int:
        return self.source.num_rows

    def slice(self, start: int, length: int) -> "ArrowRows":
        return ArrowRows(self.source.slice(start, length))

    def column(self, name: str) -> pa.Array:
        column = self.source.column(name)
        return (
            column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        )

    def field(self, name: str, *shape: int) -> np.ndarray:
        return self.column(name).flatten().to_numpy().reshape(self.num_rows, *shape)

    def object_ids(self) -> pa.Array:
        return self.column("object_id")

    def image_codes(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_codes", LegacySurveyImage.num_tokens, KEPT)

    def image_probabilities(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_probabilities", LegacySurveyImage.num_tokens, KEPT)

    def image_rest(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_rest", LegacySurveyImage.num_tokens)

    def image_query_codes(self, survey: str) -> np.ndarray:
        return self.field(
            f"{survey}_query_codes", LegacySurveyImage.num_tokens, TOP_CODES - KEPT
        )

    def image_query_probabilities(self, survey: str) -> np.ndarray:
        return self.field(
            f"{survey}_query_probabilities",
            LegacySurveyImage.num_tokens,
            TOP_CODES - KEPT,
        )

    def image_tails(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_tails", LegacySurveyImage.num_tokens)

    def spectrum_coefficients(self, survey: str) -> np.ndarray:
        return self.field(
            f"{survey}_coefficients", DESISpectrum.num_tokens - 1, SPECTRUM_TOKEN_RANK
        )

    def spectrum_offsets(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_offsets", DESISpectrum.num_tokens - 1)

    def spectrum_steps(self, survey: str) -> np.ndarray:
        return self.field(f"{survey}_steps", DESISpectrum.num_tokens - 1)

    def table_values(self, mode: str) -> np.ndarray:
        column, count, vocabulary = TABLE_MODES[mode]
        return self.field(column, count, vocabulary)


def prediction_batch(records: list[dict[str, np.ndarray]]) -> pa.RecordBatch:
    columns = []
    for field in PREDICTIONS:
        flat = np.concatenate([values[field.name] for values in records])
        columns.append(
            pa.FixedSizeListArray.from_arrays(flat, field.type.list_size)
            if pa.types.is_fixed_size_list(field.type)
            else pa.array(flat)
        )
    return pa.record_batch(columns, schema=PREDICTIONS)


class BatchWriter:
    def __init__(self, writer: FragmentWriter) -> None:
        self.writer = writer

    def write(self, records: list[dict[str, np.ndarray]]) -> None:
        self.writer.write_batch(prediction_batch(records))


class PredictionFiles:
    def __init__(self, root: str) -> None:
        self.root = root

    @cached_property
    def dataset(self) -> lance.LanceDataset:
        return stored_table(self.root, "probabilities")

    @cached_property
    def bases(self) -> dict[str, np.ndarray]:
        return load_arrays(self.root, "probability_basis")

    def count(self) -> int:
        return self.dataset.count_rows()

    def batches(self, columns: Sequence[str]) -> Iterator[PredictionRows]:
        for batch in self.dataset.to_batches(
            columns=list(columns), batch_size=PREDICTION_BATCH
        ):
            yield ArrowRows(batch)

    def take(self, galaxies: ArrayLike, columns: Sequence[str]) -> PredictionRows:
        return ArrowRows(self.dataset.take(np.asarray(galaxies), columns=list(columns)))

    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        return self.bases[f"{survey}_mean"], self.bases[f"{survey}_directions"]

    @contextmanager
    def writer(self) -> Iterator[RecordWriter]:
        with table_writer(self.root, "probabilities", PREDICTIONS) as writer:
            yield BatchWriter(writer)

    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        save_arrays(
            self.root,
            "probability_basis",
            {
                f"{survey}_{name}": value
                for survey, pair in fitted.items()
                for name, value in zip(("mean", "directions"), pair, strict=True)
            },
        )


class AionPredictionWriter(Protocol):
    @abstractmethod
    def write(self, object_ids: pa.Array, found: dict[str, np.ndarray]) -> None:
        """Append some galaxies' predictions in every mode, keyed by mode."""


class AionPredictions(Protocol):
    """Each mode's AION prediction for every galaxy, in ``tokens`` order."""

    @abstractmethod
    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        """The galaxies' predictions in a mode, in the order given."""

    @abstractmethod
    def writer(self) -> AbstractContextManager[AionPredictionWriter]:
        """Write the predictions, some galaxies' predictions in every mode at a time."""


class ModeWriters:
    def __init__(self, root: str, stack: ExitStack) -> None:
        self.root, self.stack, self.writers = root, stack, {}

    def write(self, object_ids: pa.Array, found: dict[str, np.ndarray]) -> None:
        for mode, values in found.items():
            batch = pa.record_batch(
                {
                    "object_id": object_ids,
                    "prediction": tensor_array(values.astype(np.float32)),
                }
            )
            if mode not in self.writers:
                self.writers[mode] = self.stack.enter_context(
                    table_writer(self.root, f"aion_prediction_{mode}", batch.schema)
                )
            self.writers[mode].write_batch(batch)


class AionPredictionFiles:
    def __init__(self, root: str) -> None:
        self.root = root

    @cached_property
    def datasets(self) -> dict[str, lance.LanceDataset]:
        return {
            mode: stored_table(self.root, f"aion_prediction_{mode}") for mode in MODES
        }

    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        found = self.datasets[mode].take(np.asarray(galaxies), columns=["prediction"])
        return tensor(found.column("prediction"))

    @contextmanager
    def writer(self) -> Iterator[AionPredictionWriter]:
        with ExitStack() as stack:
            yield ModeWriters(self.root, stack)


Basis = dict[str, tuple[np.ndarray, np.ndarray, np.float32, np.ndarray]]


@cache
def fitted_basis(predictions: Predictions) -> Basis:
    """Each spectrum survey's basis, its mean's square and its projected mean."""
    fitted = {}
    for survey in SPECTRUM_MODES.values():
        mean, directions = (
            part.astype(np.float32) for part in predictions.basis(survey)
        )
        fitted[survey] = (mean, directions, mean @ mean, directions @ mean)
    return fitted


def top_image_tokens(
    rows: PredictionRows, survey: str, slots: slice | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = rows.image_codes(survey)[:, slots]
    probabilities = rows.image_probabilities(survey)[:, slots]
    rest = rows.image_rest(survey)[:, slots]
    return (
        codes,
        probabilities,
        rest / (MODALITY_INFO["tok_image"]["vocab_size"] - KEPT),
    )


def query_image_tokens(
    rows: PredictionRows, survey: str, slots: slice | np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes, probabilities, _ = top_image_tokens(rows, survey, slots)
    query_codes = rows.image_query_codes(survey)[:, slots]
    query_probabilities = rows.image_query_probabilities(survey)[:, slots]
    tails = rows.image_tails(survey)[:, slots]
    return (
        np.concatenate((codes, query_codes), axis=-1),
        np.concatenate((probabilities, query_probabilities), axis=-1),
        tails / (MODALITY_INFO["tok_image"]["vocab_size"] - TOP_CODES),
    )


def dense_image_tokens(
    rows: PredictionRows, survey: str, slots: slice | np.ndarray
) -> np.ndarray:
    codes, probabilities, spread = query_image_tokens(rows, survey, slots)
    dense = np.repeat(
        spread[..., None], MODALITY_INFO["tok_image"]["vocab_size"], axis=-1
    )
    np.put_along_axis(dense, codes, probabilities, axis=-1)
    return dense


def spectrum_token_coefficients(
    rows: PredictionRows, survey: str, slots: slice | np.ndarray
) -> np.ndarray:
    quantized = rows.spectrum_coefficients(survey)[:, slots]
    offsets = rows.spectrum_offsets(survey)[:, slots]
    steps = rows.spectrum_steps(survey)[:, slots]
    return offsets[..., None] + quantized * steps[..., None]


def distributions(mode: str, form: np.ndarray, basis: Basis) -> np.ndarray:
    if mode in SPECTRUM_MODES:
        mean, directions, _, _ = basis[SPECTRUM_MODES[mode]]
        return mean + form @ directions
    return form
