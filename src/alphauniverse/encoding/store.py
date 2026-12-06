from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import cached_property
from typing import Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from alphauniverse.config import STORE_COLUMNS, store_schema, stored_table, table_writer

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


class RowBatcher:
    def __init__(self, writer: pa.ipc.RecordBatchFileWriter, schema: pa.Schema) -> None:
        self.writer, self.schema, self.rows = writer, schema, []

    def write(self, rows: list[dict]) -> None:
        self.rows.extend(rows)
        if len(self.rows) >= BATCH:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.writer.write_batch(pa.RecordBatch.from_pylist(self.rows, self.schema))
            self.rows = []


class CellFiles:
    def __init__(self, role: str) -> None:
        self.role = role

    @cached_property
    def table(self) -> pa.Table:
        return stored_table(self.role).to_table()

    def count(self) -> int:
        return self.table.num_rows

    def object_ids(self) -> pa.Array:
        return self.table.column("object_id").combine_chunks()

    def cells(self, survey: str) -> pa.ChunkedArray:
        return self.table.column(survey)

    @contextmanager
    def writer(self) -> Iterator[CellWriter]:
        schema = store_schema(self.role)
        with table_writer(self.role, schema) as writer:
            batcher = RowBatcher(writer, schema)
            yield batcher
            batcher.flush()


TOKENS_STORE: Cells = CellFiles("tokens")
ENCODED_STORE: Cells = CellFiles("encoded")


def object_ids() -> pa.Array:
    return TOKENS_STORE.object_ids()


def rows(identifiers: pa.Array | list[str]) -> np.ndarray:
    found = pc.index_in(identifiers, value_set=object_ids())
    if found.null_count:
        raise ValueError("unknown object_id")
    return found.to_numpy()


def observed(column: str) -> np.ndarray:
    return pc.is_valid(TOKENS_STORE.cells(column)).to_numpy()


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
