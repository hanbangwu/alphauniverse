from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import AION_EMBEDDING_DIM, AION_MODALITIES, WIDTHS, device
from alphauniverse.predictions.store import Basis, PredictionRows, fitted_basis
from alphauniverse.search.artifacts.menus import (
    embedding_tables,
    every_galaxy,
    write_menus,
)
from alphauniverse.search.slot_level_search import slot_embeddings

if TYPE_CHECKING:
    from alphauniverse.build import Build


def unit_embeddings(
    rows: PredictionRows, mode: str, tables: torch.Tensor, basis: Basis
) -> torch.Tensor:
    return F.normalize(slot_embeddings(rows, mode, tables, basis), dim=-1)


def generate_slot_index(build: "Build") -> None:
    """Build an inverted file index of every galaxy's slots for each AION modality.

    A slot's vector is AION's token embedding table weighted by the slot's
    predicted token distribution, normalized. Spherical k-means on the GPU,
    when there is one, clusters each modality's vectors into
    ``4 * sqrt(vectors)`` clusters.
    """
    arrays = {}
    for mode, modalities in AION_MODALITIES.items():
        tables = embedding_tables(modalities)
        on_device = tables.to(device(), torch.float32)
        vectors = every_galaxy(
            build.predictions,
            mode,
            partial(
                unit_embeddings,
                mode=mode,
                tables=on_device,
                basis=fitted_basis(build.predictions),
            ),
            np.empty(
                (build.predictions.count(), WIDTHS[mode], AION_EMBEDDING_DIM),
                np.float16,
            ),
        )
        for index, (modality, table) in enumerate(zip(modalities, tables, strict=True)):
            span = slice(None) if len(modalities) == 1 else slice(index, index + 1)
            slots = np.arange(WIDTHS[mode], dtype=np.int16)[span]
            flat = vectors[:, span].reshape(-1, AION_EMBEDDING_DIM)
            arrays[f"{modality}_embedding"] = table.numpy(force=True)
            arrays[f"{modality}_centroids"] = write_menus(
                build.slot_index,
                modality,
                flat,
                {
                    "galaxy": np.repeat(
                        np.arange(len(vectors), dtype=np.int32), len(slots)
                    ),
                    "slot": np.tile(slots, len(vectors)),
                    "vector": flat,
                },
            )
    build.slot_index.save_master_menu(arrays)
