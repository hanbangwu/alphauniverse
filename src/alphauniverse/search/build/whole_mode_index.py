from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import AION_EMBEDDING_DIM, AION_MODALITIES, device
from alphauniverse.predictions.store import PredictionRows
from alphauniverse.search.build.menus import (
    embedding_tables,
    every_galaxy,
    write_menus,
)
from alphauniverse.search.slot_level_search import slot_embeddings
from alphauniverse.search.store import WHOLE_MODE_INDEX_STORE
from alphauniverse.search.whole_mode_search import mode_means


def galaxy_means(rows: PredictionRows, mode: str, tables: torch.Tensor) -> torch.Tensor:
    return mode_means(slot_embeddings(rows, mode, tables), mode)


def generate_whole_mode_index() -> None:
    """Build an inverted file index of every galaxy's mean vector for each AION modality.

    A galaxy's vector in a modality is the mean over the modality's slots of
    AION's token embedding table weighted by the slot's predicted token
    distribution, unnormalized. Spherical k-means on the GPU, when there is
    one, clusters each modality's vector directions into
    ``4 * sqrt(galaxies)`` clusters.
    """
    arrays = {}
    for mode, modalities in AION_MODALITIES.items():
        tables = embedding_tables(modalities).to(device(), torch.float32)
        means = every_galaxy(
            partial(galaxy_means, mode=mode, tables=tables),
            (len(modalities), AION_EMBEDDING_DIM),
        )
        for index, modality in enumerate(modalities):
            raw = means[:, index]
            arrays[f"{modality}_centroids"] = write_menus(
                WHOLE_MODE_INDEX_STORE,
                modality,
                F.normalize(torch.from_numpy(raw).float(), dim=-1).numpy(),
                {"galaxy": np.arange(len(raw), dtype=np.int32), "vector": raw},
            )
    WHOLE_MODE_INDEX_STORE.save_master_menu(arrays)
