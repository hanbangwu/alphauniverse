from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import AION_MODALITIES, QUERY_COLUMNS, galaxy_count
from alphauniverse.data import data
from alphauniverse.predictions.store import fitted_basis
from alphauniverse.search import pql
from alphauniverse.search.slot_level_search import matched, slot_embeddings, tables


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
        embeddings = slot_embeddings(
            data().predictions.take([query.galaxy], QUERY_COLUMNS[mode]),
            mode,
            tables(mode),
            fitted_basis(data().predictions),
        )
        means = mode_means(embeddings, mode)
        directions = F.normalize(means[0], dim=-1)
        for modality, direction in zip(AION_MODALITIES[mode], directions, strict=True):
            galaxies, found = matched(
                data().whole_mode_index, modality, direction[None]
            )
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
        pql.maps(forms, pql.slot_peaks(forms), pql.match_rows(galaxies)),
    )
