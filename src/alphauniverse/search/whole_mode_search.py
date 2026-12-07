from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import AION_MODALITIES, galaxy_count
from alphauniverse.predictions.store import PREDICTIONS_STORE, row
from alphauniverse.search import pql
from alphauniverse.search.slot_level_search import matched, slot_embeddings, tables
from alphauniverse.search.store import WHOLE_MODE_INDEX_STORE


class ModeResults(NamedTuple):
    galaxies: np.ndarray
    scores: np.ndarray
    predicted: list[list[str]]
    maps: dict[str, np.ndarray]


def mode_means(embeddings: torch.Tensor, mode: str) -> torch.Tensor:
    """Each galaxy's mean slot embedding in each of the mode's AION modalities."""
    if len(AION_MODALITIES[mode]) == 1:
        return embeddings.mean(dim=1, keepdim=True)
    return embeddings


def search(query: pql.ModeQuery) -> ModeResults:
    scored = np.full(galaxy_count(), -np.inf, np.float32)
    for mode in query.modes:
        means = mode_means(slot_embeddings(row(query.galaxy), mode, tables(mode)), mode)
        directions = F.normalize(means[0], dim=-1)
        for modality, direction in zip(AION_MODALITIES[mode], directions, strict=True):
            galaxies, found = matched(WHOLE_MODE_INDEX_STORE, modality, direction[None])
            np.maximum.at(scored, galaxies, found)
    galaxies = pql.ranked(
        scored, query.galaxy, query.matches, query.modes if query.observed_only else ()
    )
    galaxies = galaxies[(galaxies == query.galaxy) | np.isfinite(scored[galaxies])]
    forms = pql.galaxy_forms(query.galaxy)
    return ModeResults(
        galaxies,
        scored[galaxies],
        pql.predicted(query.modes, galaxies),
        pql.maps(forms, pql.slot_peaks(forms), PREDICTIONS_STORE.take(galaxies)),
    )
