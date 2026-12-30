from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    AION_MODALITIES,
    MODALITY_MODES,
    device,
    tensor,
)
from alphauniverse.predictions.store import Basis, PredictionRows, fitted_basis
from alphauniverse.search.artifacts.menus import (
    embedding_tables,
    every_galaxy,
    write_menus,
)
from alphauniverse.search.slot_level_search import slot_embeddings
from alphauniverse.search.store import VectorIndex
from alphauniverse.search.whole_mode_search import mode_means

if TYPE_CHECKING:
    from alphauniverse.build import Build


def galaxy_means(
    rows: PredictionRows, mode: str, tables: torch.Tensor, basis: Basis
) -> torch.Tensor:
    return mode_means(slot_embeddings(rows, mode, tables, basis), mode)


def generate_whole_mode_index(build: "Build") -> None:
    """Build an inverted file index of every galaxy's mean vector for each AION modality.

    A galaxy's vector in a modality is the mean over the modality's slots of
    AION's token embedding table weighted by the slot's predicted token
    distribution, unnormalized. Spherical k-means on the GPU, when there is
    one, clusters each modality's vector directions into
    ``4 * sqrt(galaxies)`` clusters.
    """
    means = np.empty(
        (build.predictions.count(), len(MODALITY_MODES), AION_EMBEDDING_DIM),
        np.float16,
    )
    start = 0
    for mode, modalities in AION_MODALITIES.items():
        tables = embedding_tables(modalities).to(device(), torch.float32)
        every_galaxy(
            build.predictions,
            mode,
            partial(
                galaxy_means,
                mode=mode,
                tables=tables,
                basis=fitted_basis(build.predictions),
            ),
            means[:, start : start + len(modalities)],
        )
        start += len(modalities)
    arrays = {}
    for index, modality in enumerate(MODALITY_MODES):
        raw = means[:, index]
        arrays[f"{modality}_centroids"] = write_menus(
            build.whole_mode_index,
            modality,
            F.normalize(torch.from_numpy(raw).float(), dim=-1).numpy(),
            {"galaxy": np.arange(len(raw), dtype=np.int32), "vector": raw},
        )
    build.whole_mode_index.save_master_menu(arrays)


def stored_means(index: VectorIndex, galaxies: int) -> np.ndarray:
    """Every galaxy's mean vector in every AION modality, as the whole-mode index
    stores them: ``float16``, galaxies × ``MODALITY_MODES`` × 768."""
    found = np.empty((galaxies, len(MODALITY_MODES), AION_EMBEDDING_DIM), np.float16)
    menu = index.master_menu()
    for position, modality in enumerate(MODALITY_MODES):
        clusters = range(len(menu[f"{modality}_centroids"]))
        menus = index.menus(modality, clusters)
        found[menus.column("galaxy").to_numpy(), position] = tensor(
            menus.column("vector")
        )
    return found
