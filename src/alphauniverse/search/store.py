from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol

import fsspec
import numpy as np
import pyarrow as pa
from safetensors.numpy import load

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    SLOT_INDEX_REPOSITORY,
    SLOT_INDEX_REVISION,
    save_arrays,
    table_writer,
    tensor_array,
)

SLOT_MENU = pa.schema(
    [
        pa.field("galaxy", pa.int32()),
        pa.field("slot", pa.int16()),
        pa.field("vector", pa.list_(pa.float16(), AION_EMBEDDING_DIM)),
    ]
)


class MenuWriter(Protocol):
    def write(self, galaxies: np.ndarray, slots: np.ndarray, vectors: np.ndarray):
        """Write one cluster's slots: galaxy rows, slots in their mode, unit vectors."""
        ...


class SlotIndex(Protocol):
    """Each AION modality's inverted file index of every galaxy's slot vectors.

    The master menu holds ``<modality>_centroids`` (clusters × 768) and
    ``<modality>_embedding`` (vocabulary × 768), AION's token embedding table,
    in ``float16``. A modality's menus hold one record batch of ``SLOT_MENU``
    per cluster, in cluster order.
    """

    def master_menu(self) -> dict[str, np.ndarray]: ...

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        """The slots of a modality's clusters, read without the other clusters."""
        ...

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None: ...

    def menu_writer(self, modality: str) -> AbstractContextManager[MenuWriter]:
        """Write a modality's menus, one cluster at a time, in cluster order."""
        ...


class MenuBatches:
    def __init__(self, writer: pa.ipc.RecordBatchFileWriter) -> None:
        self.writer = writer

    def write(self, galaxies: np.ndarray, slots: np.ndarray, vectors: np.ndarray):
        self.writer.write_batch(
            pa.record_batch(
                [
                    pa.array(galaxies, pa.int32()),
                    pa.array(slots, pa.int16()),
                    tensor_array(vectors),
                ],
                schema=SLOT_MENU,
            )
        )


class SlotIndexFiles:
    def __init__(self, root: str) -> None:
        self.root = root

    def master_menu(self) -> dict[str, np.ndarray]:
        with fsspec.open(f"{self.root}/slot_master_menu.safetensors") as stored:
            return load(stored.read())

    def menus(self, modality: str, clusters: Sequence[int]) -> pa.Table:
        with fsspec.open(f"{self.root}/slot_menus_{modality}.arrow") as stored:
            reader = pa.ipc.open_file(stored)
            return pa.Table.from_batches(
                [reader.get_batch(cluster) for cluster in clusters], SLOT_MENU
            )

    def save_master_menu(self, arrays: dict[str, np.ndarray]) -> None:
        save_arrays("slot_master_menu", arrays)

    @contextmanager
    def menu_writer(self, modality: str) -> Iterator[MenuWriter]:
        with table_writer(f"slot_menus_{modality}", SLOT_MENU) as writer:
            yield MenuBatches(writer)


SLOT_INDEX_STORE: SlotIndex = SlotIndexFiles(
    f"hf://datasets/{SLOT_INDEX_REPOSITORY}@{SLOT_INDEX_REVISION}"
)
