from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import cache, cached_property
from typing import Protocol

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphauniverse.config import (
    STORE_COLUMNS,
    FragmentWriter,
    store_schema,
    stored_table,
    table_writer,
)

BATCH = 128


class CellWriter(Protocol):
    def write(self, rows: list[dict]) -> None: ...


class Cells(Protocol):
    """A store: per galaxy, one cell per token survey, null where unobserved.

    ``tokens`` holds AION's token ids (``uint32``) and ``encoded`` its
    768-dimensional ``float16`` embeddings, in dataset order.
    """

    def count(self) -> int:
        """The number of galaxies."""
        ...

    def object_ids(self) -> pa.Array:
        """Each galaxy's Legacy Survey ``object_id``, in order."""
        ...

    def cells(self, survey: str) -> pa.ChunkedArray:
        """Each galaxy's cell for a column of ``STORE_COLUMNS``."""
        ...

    def writer(self) -> AbstractContextManager[CellWriter]:
        """Write the store, a list of rows of ``object_id`` and cells at a time.

        The store appears only once the context exits without an error.
        """
        ...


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
    identifiers = store.object_ids()
    columns = {survey: store.cells(survey) for survey in STORE_COLUMNS}
    for start in range(0, store.count(), BATCH):
        names = identifiers.slice(start, BATCH).to_pylist()
        cells = {
            survey: column.slice(start, BATCH).to_pylist()
            for survey, column in columns.items()
        }
        for index, name in enumerate(names):
            yield {"object_id": name} | {
                survey: values[index] for survey, values in cells.items()
            }
