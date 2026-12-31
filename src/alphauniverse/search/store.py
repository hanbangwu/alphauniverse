from abc import abstractmethod
from collections.abc import Iterable, Sequence
from functools import cache
from typing import Protocol

import lance
import numpy as np
import pyarrow as pa

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    WEMM_DIM,
    artifact,
    load_arrays,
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
TEXT_MENU = pa.schema(
    [
        pa.field("galaxy", pa.int32()),
        pa.field("modality", pa.int8()),
        pa.field("vector", pa.list_(pa.float16(), WEMM_DIM)),
    ]
)
CLUSTER = pa.field("cluster", pa.int32(), nullable=False)


def menu_batch(schema: pa.Schema, columns: dict[str, np.ndarray]) -> pa.RecordBatch:
    """One cluster's rows: each field of ``schema`` mapped to its values."""
    return pa.record_batch(
        [
            tensor_array(columns[field.name])
            if pa.types.is_fixed_size_list(field.type)
            else pa.array(columns[field.name], field.type)
            for field in schema
        ],
        schema=schema,
    )


@cache
def opened(uri: str) -> lance.LanceDataset:
    return lance.dataset(uri)


class VectorIndex(Protocol):
    """An inverted file index of vectors for each AION modality, or of every
    text vector under ``config.TEXT_MENUS``.

    The master menu holds ``<modality>_centroids`` (clusters × the vectors'
    width, ``float16``)
    and any other arrays the index needs. A modality's menus hold its rows in
    cluster order, each with its cluster under ``cluster``.
    """

    @abstractmethod
    def master_menu(self) -> dict[str, np.ndarray]:
        """The centroids and the index's other arrays, by name."""

    @abstractmethod
    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        """The rows of a modality's clusters, read without the other clusters."""

    @abstractmethod
    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        """Write the centroids and the index's other arrays, by name."""

    @abstractmethod
    def save_menus(
        self, modality: str, clusters: Iterable[dict[str, np.ndarray]]
    ) -> None:
        """Write a modality's menus: each cluster's columns, in cluster order."""


class IndexFiles:
    def __init__(self, root: str, name: str, schema: pa.Schema) -> None:
        self.root, self.name, self.schema = root, name, schema

    def master_menu(self) -> dict[str, np.ndarray]:
        return load_arrays(self.root, f"{self.name}_master_menu")

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        return opened(artifact(self.root, f"{self.name}_menus_{modality}")).to_table(
            columns=self.schema.names,
            filter=f"cluster IN ({', '.join(map(str, clusters))})",
        )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        save_arrays(self.root, f"{self.name}_master_menu", arrays)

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
            self.root,
            role,
            pa.RecordBatchReader.from_batches(self.schema.append(CLUSTER), batches),
        )
        stored_table(self.root, role).create_scalar_index("cluster", "BTREE")
