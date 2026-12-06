from collections.abc import Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from functools import cache, cached_property
from typing import Protocol

import numpy as np
import pyarrow as pa
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage
from numpy.typing import ArrayLike
from safetensors.numpy import load_file

from alphauniverse.config import (
    KEPT,
    MODES,
    PREDICTIONS,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_RANK,
    TABLE_MODES,
    TOP_CODES,
    artifact,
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
    def num_rows(self) -> int: ...

    def slice(self, start: int, length: int) -> "PredictionRows": ...

    def object_ids(self) -> pa.Array: ...

    def image_codes(self, survey: str) -> np.ndarray: ...

    def image_probabilities(self, survey: str) -> np.ndarray: ...

    def image_rest(self, survey: str) -> np.ndarray: ...

    def image_query_codes(self, survey: str) -> np.ndarray: ...

    def image_query_probabilities(self, survey: str) -> np.ndarray: ...

    def image_tails(self, survey: str) -> np.ndarray: ...

    def spectrum_coefficients(self, survey: str) -> np.ndarray: ...

    def spectrum_offsets(self, survey: str) -> np.ndarray: ...

    def spectrum_steps(self, survey: str) -> np.ndarray: ...

    def table_values(self, mode: str) -> np.ndarray:
        """A catalog mode's value distributions, one per column of the mode."""
        ...


class RecordWriter(Protocol):
    def write(self, records: list[dict[str, np.ndarray]]) -> None: ...


class Predictions(Protocol):
    """AION's stored predictions for every galaxy, in ``tokens`` order."""

    def count(self) -> int: ...

    def batches(self) -> list[PredictionRows]:
        """Every galaxy, in the batches the predictions were written in."""
        ...

    def take(self, galaxies: ArrayLike) -> PredictionRows:
        """The galaxies' predictions, in the order given."""
        ...

    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        """A spectrum survey's mean distribution and its basis directions."""
        ...

    def writer(self) -> AbstractContextManager[RecordWriter]:
        """Write the predictions, a list of per-galaxy records at a time.

        A record maps each field of ``config.PREDICTIONS`` to its values.
        """
        ...

    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        """Write each spectrum survey's mean distribution and basis directions."""
        ...


class ArrowRows:
    def __init__(
        self, source: pa.Table | pa.RecordBatch, galaxies: np.ndarray | None = None
    ) -> None:
        self.source, self.galaxies = source, galaxies

    @property
    def num_rows(self) -> int:
        return self.source.num_rows if self.galaxies is None else len(self.galaxies)

    def slice(self, start: int, length: int) -> "ArrowRows":
        if self.galaxies is None:
            return ArrowRows(self.source.slice(start, length))
        return ArrowRows(self.source, self.galaxies[start : start + length])

    def field(self, name: str, *shape: int) -> np.ndarray:
        column = self.source.column(name)
        if self.galaxies is not None:
            column = column.take(self.galaxies)
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        return column.flatten().to_numpy().reshape(self.num_rows, *shape)

    def object_ids(self) -> pa.Array:
        column = self.source.column("object_id")
        if self.galaxies is not None:
            column = column.take(self.galaxies)
        return (
            column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
        )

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
    def __init__(self, writer: pa.ipc.RecordBatchFileWriter) -> None:
        self.writer = writer

    def write(self, records: list[dict[str, np.ndarray]]) -> None:
        self.writer.write_batch(prediction_batch(records))


class PredictionFiles:
    @cached_property
    def table(self) -> pa.Table:
        return stored_table("probabilities").to_table()

    @cached_property
    def bases(self) -> dict[str, np.ndarray]:
        return load_file(artifact("probability_basis"))

    def count(self) -> int:
        return self.table.num_rows

    def batches(self) -> list[PredictionRows]:
        return [ArrowRows(batch) for batch in self.table.to_batches()]

    def take(self, galaxies: ArrayLike) -> PredictionRows:
        return ArrowRows(self.table, np.asarray(galaxies))

    def basis(self, survey: str) -> tuple[np.ndarray, np.ndarray]:
        return self.bases[f"{survey}_mean"], self.bases[f"{survey}_directions"]

    @contextmanager
    def writer(self) -> Iterator[RecordWriter]:
        with table_writer("probabilities", PREDICTIONS) as writer:
            yield BatchWriter(writer)

    def save_basis(self, fitted: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        save_arrays(
            "probability_basis",
            {
                f"{survey}_{name}": value
                for survey, pair in fitted.items()
                for name, value in zip(("mean", "directions"), pair, strict=True)
            },
        )


class AionPredictionWriter(Protocol):
    def write(self, object_ids: pa.Array, found: dict[str, np.ndarray]) -> None: ...


class AionPredictions(Protocol):
    """Each mode's AION prediction for every galaxy, in ``tokens`` order."""

    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        """The galaxies' predictions in a mode, in the order given."""
        ...

    def writer(self) -> AbstractContextManager[AionPredictionWriter]:
        """Write the predictions, some galaxies' predictions in every mode at a time."""
        ...


class ModeWriters:
    def __init__(self, stack: ExitStack) -> None:
        self.stack, self.writers = stack, {}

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
                    table_writer(f"aion_prediction_{mode}", batch.schema)
                )
            self.writers[mode].write_batch(batch)


class AionPredictionFiles:
    @cached_property
    def columns(self) -> dict[str, pa.ChunkedArray]:
        return {
            mode: stored_table(f"aion_prediction_{mode}")
            .to_table()
            .column("prediction")
            for mode in MODES
        }

    def prediction(self, mode: str, galaxies: ArrayLike) -> np.ndarray:
        return tensor(self.columns[mode].take(galaxies))

    @contextmanager
    def writer(self) -> Iterator[AionPredictionWriter]:
        with ExitStack() as stack:
            yield ModeWriters(stack)


PREDICTIONS_STORE: Predictions = PredictionFiles()
AION_PREDICTIONS_STORE: AionPredictions = AionPredictionFiles()


def row(galaxy: int) -> PredictionRows:
    return PREDICTIONS_STORE.take([galaxy])


@cache
def basis() -> dict[str, tuple[np.ndarray, np.ndarray, np.float32, np.ndarray]]:
    fitted = {}
    for survey in SPECTRUM_MODES.values():
        mean, directions = (
            part.astype(np.float32) for part in PREDICTIONS_STORE.basis(survey)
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


def distributions(mode: str, form: np.ndarray) -> np.ndarray:
    if mode in SPECTRUM_MODES:
        mean, directions, _, _ = basis()[SPECTRUM_MODES[mode]]
        return mean + form @ directions
    return form
