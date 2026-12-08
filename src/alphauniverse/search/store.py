from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol

import fsspec
import numpy as np
import pyarrow as pa
from safetensors.numpy import load

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    INDEX_REPOSITORY,
    INDEX_REVISION,
    save_arrays,
    table_writer,
    tensor_array,
)

VECTOR = pa.field("vector", pa.list_(pa.float16(), AION_EMBEDDING_DIM))
SLOT_MENU = pa.schema(
    [pa.field("galaxy", pa.int32()), pa.field("slot", pa.int16()), VECTOR]
)
WHOLE_MODE_MENU = pa.schema([pa.field("galaxy", pa.int32()), VECTOR])


class MenuWriter(Protocol):
    def write(self, columns: dict[str, np.ndarray]) -> None:
        """Write one cluster: each field of the index's schema mapped to its values."""
        ...


class VectorIndex(Protocol):
    """An inverted file index of vectors for each AION modality.

    The master menu holds ``<modality>_centroids`` (clusters × 768, ``float16``)
    and any other arrays the index needs. A modality's menus hold one record
    batch per cluster, in cluster order.
    """

    def master_menu(self) -> dict[str, np.ndarray]: ...

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        """The rows of a modality's clusters, read without the other clusters."""
        ...

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None: ...

    def menu_writer(self, modality: str) -> AbstractContextManager[MenuWriter]:
        """Write a modality's menus, one cluster at a time, in cluster order."""
        ...


class MenuBatches:
    def __init__(self, writer: pa.ipc.RecordBatchFileWriter, schema: pa.Schema):
        self.writer, self.schema = writer, schema

    def write(self, columns: dict[str, np.ndarray]) -> None:
        self.writer.write_batch(
            pa.record_batch(
                [
                    tensor_array(columns[field.name])
                    if field == VECTOR
                    else pa.array(columns[field.name], field.type)
                    for field in self.schema
                ],
                schema=self.schema,
            )
        )


class IndexFiles:
    def __init__(self, root: str, name: str, schema: pa.Schema) -> None:
        self.root, self.name, self.schema = root, name, schema

    def master_menu(self) -> dict[str, np.ndarray]:
        with fsspec.open(f"{self.root}/{self.name}_master_menu.safetensors") as stored:
            return load(stored.read())

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        with fsspec.open(
            f"{self.root}/{self.name}_menus_{modality}.arrow", cache_type="none"
        ) as stored:
            reader = pa.ipc.open_file(stored)
            return pa.Table.from_batches(
                [reader.get_batch(cluster) for cluster in clusters], self.schema
            )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        save_arrays(f"{self.name}_master_menu", arrays)

    @contextmanager
    def menu_writer(self, modality: str) -> Iterator[MenuWriter]:
        with table_writer(f"{self.name}_menus_{modality}", self.schema) as writer:
            yield MenuBatches(writer, self.schema)


INDEX_ROOT = f"hf://datasets/{INDEX_REPOSITORY}@{INDEX_REVISION}"
SLOT_INDEX_STORE: VectorIndex = IndexFiles(INDEX_ROOT, "slot", SLOT_MENU)
WHOLE_MODE_INDEX_STORE: VectorIndex = IndexFiles(
    INDEX_ROOT, "whole_mode", WHOLE_MODE_MENU
)
