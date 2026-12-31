from abc import abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from functools import cache, cached_property
from typing import Protocol

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import ArrayLike

from alphauniverse.config import (
    STORE_COLUMNS,
    FragmentWriter,
    store_schema,
    stored_table,
    table_writer,
)

BATCH = 128


class CellWriter(Protocol):
    @abstractmethod
    def write(self, rows: list[dict]) -> None:
        """Append rows of ``object_id`` and cells."""


class Cells(Protocol):
    """A store: per galaxy, one cell per token survey, null where unobserved.

    ``tokens`` holds AION's token ids (``uint32``) and ``encoded`` its
    768-dimensional ``float16`` embeddings, in dataset order.
    """

    @abstractmethod
    def count(self) -> int:
        """The number of galaxies."""

    @abstractmethod
    def object_ids(self) -> pa.Array:
        """Each galaxy's Legacy Survey ``object_id``, in order."""

    @abstractmethod
    def cells(self, survey: str) -> pa.ChunkedArray:
        """Each galaxy's cell for a column of ``STORE_COLUMNS``."""

    @abstractmethod
    def take(self, survey: str, galaxies: ArrayLike) -> pa.Array:
        """The galaxies' cells for a column, in the order given, read without the others."""

    @abstractmethod
    def batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        """Every galaxy's ``columns``, in batches of ``BATCH``, read as iterated."""

    @abstractmethod
    def writer(self) -> AbstractContextManager[CellWriter]:
        """Write the store, a list of rows of ``object_id`` and cells at a time.

        The store appears only once the context exits without an error.
        """


class RowWriter:
    def __init__(self, writer: FragmentWriter, schema: pa.Schema) -> None:
        self.writer, self.schema = writer, schema

    def write(self, rows: list[dict]) -> None:
        self.writer.write_batch(pa.RecordBatch.from_pylist(rows, self.schema))


class CellFiles:
    def __init__(self, root: str, role: str) -> None:
        self.root, self.role = root, role

    @cached_property
    def dataset(self) -> lance.LanceDataset:
        return stored_table(self.root, self.role)

    def count(self) -> int:
        return self.dataset.count_rows()

    def object_ids(self) -> pa.Array:
        return self.cells("object_id").combine_chunks()

    def cells(self, survey: str) -> pa.ChunkedArray:
        return self.dataset.to_table(columns=[survey]).column(survey)

    def take(self, survey: str, galaxies: ArrayLike) -> pa.Array:
        found = self.dataset.take(np.asarray(galaxies), columns=[survey])
        return found.column(survey).combine_chunks()

    def batches(self, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
        return self.dataset.to_batches(columns=list(columns), batch_size=BATCH)

    @contextmanager
    def writer(self) -> Iterator[CellWriter]:
        schema = store_schema(self.role)
        with table_writer(self.root, self.role, schema) as writer:
            yield RowWriter(writer, schema)


@cache
def object_ids(tokens: Cells) -> pa.Array:
    """Each galaxy's Legacy Survey ``object_id``, in ``tokens`` order."""
    return tokens.object_ids()


def rows(tokens: Cells, identifiers: pa.Array | list[str]) -> np.ndarray:
    found = pc.index_in(identifiers, value_set=object_ids(tokens))
    if found.null_count:
        raise ValueError("unknown object_id")
    return found.to_numpy()


@cache
def observed(tokens: Cells, column: str) -> np.ndarray:
    return pc.is_valid(tokens.cells(column)).to_numpy()


def galaxy_rows(store: Cells) -> Iterator[dict]:
    for batch in store.batches(("object_id", *STORE_COLUMNS)):
        yield from batch.to_pylist()
