from collections.abc import Iterable, Sequence
from functools import cache
from typing import Protocol

import fsspec
import lance
import numpy as np
import pyarrow as pa
from safetensors.numpy import load

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    INDEX_REPOSITORY,
    INDEX_REVISION,
    save_arrays,
    save_table,
    stored_table,
    tensor_array,
)

VECTOR = pa.field("vector", pa.list_(pa.float16(), AION_EMBEDDING_DIM))
SLOT_MENU = pa.schema(
    [pa.field("galaxy", pa.int32()), pa.field("slot", pa.int16()), VECTOR]
)
WHOLE_MODE_MENU = pa.schema([pa.field("galaxy", pa.int32()), VECTOR])
CLUSTER = pa.field("cluster", pa.int32(), nullable=False)


def menu_batch(schema: pa.Schema, columns: dict[str, np.ndarray]) -> pa.RecordBatch:
    """One cluster's rows: each field of ``schema`` mapped to its values."""
    return pa.record_batch(
        [
            tensor_array(columns[field.name])
            if field == VECTOR
            else pa.array(columns[field.name], field.type)
            for field in schema
        ],
        schema=schema,
    )


@cache
def opened(uri: str) -> lance.LanceDataset:
    return lance.dataset(uri)


class VectorIndex(Protocol):
    """An inverted file index of vectors for each AION modality.

    The master menu holds ``<modality>_centroids`` (clusters × 768, ``float16``)
    and any other arrays the index needs. A modality's menus hold its rows in
    cluster order, each with its cluster under ``cluster``.
    """

    def master_menu(self) -> dict[str, np.ndarray]: ...

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        """The rows of a modality's clusters, read without the other clusters."""
        ...

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None: ...

    def save_menus(
        self, modality: str, clusters: Iterable[dict[str, np.ndarray]]
    ) -> None:
        """Write a modality's menus: each cluster's columns, in cluster order."""
        ...


class IndexFiles:
    def __init__(self, root: str, name: str, schema: pa.Schema) -> None:
        self.root, self.name, self.schema = root, name, schema

    def master_menu(self) -> dict[str, np.ndarray]:
        with fsspec.open(f"{self.root}/{self.name}_master_menu.safetensors") as stored:
            return load(stored.read())

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        return opened(f"{self.root}/{self.name}_menus_{modality}.lance").to_table(
            columns=self.schema.names,
            filter=f"cluster IN ({', '.join(map(str, clusters))})",
        )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        save_arrays(f"{self.name}_master_menu", arrays)

    def save_menus(
        self, modality: str, clusters: Iterable[dict[str, np.ndarray]]
    ) -> None:
        batches = (
            menu_batch(self.schema, columns).append_column(
                CLUSTER,
                pa.array(np.full(len(columns["galaxy"]), cluster), CLUSTER.type),
            )
            for cluster, columns in enumerate(clusters)
        )
        role = f"{self.name}_menus_{modality}"
        save_table(
            role,
            pa.RecordBatchReader.from_batches(self.schema.append(CLUSTER), batches),
        )
        stored_table(role).create_scalar_index("cluster", "BTREE")


INDEX_ROOT = f"hf://datasets/{INDEX_REPOSITORY}@{INDEX_REVISION}"
SLOT_INDEX_STORE: VectorIndex = IndexFiles(INDEX_ROOT, "slot", SLOT_MENU)
WHOLE_MODE_INDEX_STORE: VectorIndex = IndexFiles(
    INDEX_ROOT, "whole_mode", WHOLE_MODE_MENU
)
