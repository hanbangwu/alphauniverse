from functools import cache
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import (
    IMAGE_MODES,
    PROBED_CLUSTERS,
    SLOT_INDEXES,
    SPECTRUM_MODES,
    device,
    galaxy_count,
    tensor,
)
from alphauniverse.predictions.store import (
    PREDICTIONS_STORE,
    PredictionRows,
    dense_image_tokens,
    distributions,
    row,
    spectrum_token_coefficients,
)
from alphauniverse.search import pql
from alphauniverse.search.store import SLOT_INDEX_STORE


class SlotResults(NamedTuple):
    galaxies: np.ndarray
    scores: np.ndarray
    sums: dict[str, np.ndarray]
    predicted: list[list[str]]
    maps: dict[str, np.ndarray]
    positions: dict[str, np.ndarray]


def slot_vectors(rows: PredictionRows, mode: str, tables: torch.Tensor) -> torch.Tensor:
    """Each galaxy's unit slot vectors in a mode: AION's token embeddings, weighted
    by the slot's predicted token distribution.

    ``tables`` holds one embedding table for every slot, or one per slot.
    """
    if mode in IMAGE_MODES:
        found = dense_image_tokens(rows, IMAGE_MODES[mode], slice(None))
    elif mode in SPECTRUM_MODES:
        found = distributions(
            mode, spectrum_token_coefficients(rows, SPECTRUM_MODES[mode], slice(None))
        )
    else:
        found = rows.table_values(mode)
    probabilities = torch.from_numpy(found).to(tables).transpose(0, 1)
    return F.normalize((probabilities @ tables).transpose(0, 1), dim=-1)


def covered(mode: str, index: int, slots: np.ndarray) -> np.ndarray:
    return slots if len(SLOT_INDEXES[mode]) == 1 else slots[slots == index]


@cache
def master_menu() -> dict[str, torch.Tensor]:
    return {
        name: torch.from_numpy(values).to(device(), torch.float32)
        for name, values in SLOT_INDEX_STORE.master_menu().items()
    }


def tables(mode: str) -> torch.Tensor:
    return torch.stack(
        [master_menu()[f"{modality}_embedding"] for modality in SLOT_INDEXES[mode]]
    )


def matched(modality: str, queries: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    centroids = master_menu()[f"{modality}_centroids"]
    probed = (queries @ centroids.T).topk(min(PROBED_CLUSTERS, len(centroids))).indices
    menus = SLOT_INDEX_STORE.menus(modality, probed.unique().tolist())
    vectors = torch.from_numpy(tensor(menus.column("vector"))).to(queries)
    best = (vectors @ queries.T).amax(dim=1)
    return menus.column("galaxy").to_numpy(), best.numpy(force=True)


def mode_scores(galaxy: int, mode: str, slots: np.ndarray) -> np.ndarray:
    queries = slot_vectors(row(galaxy), mode, tables(mode))[0]
    best = np.full(galaxy_count(), -np.inf, np.float32)
    for index, modality in enumerate(SLOT_INDEXES[mode]):
        if len(chosen := covered(mode, index, slots)):
            galaxies, found = matched(modality, queries[torch.from_numpy(chosen)])
            np.maximum.at(best, galaxies, found)
    return best


def search(query: pql.Query) -> SlotResults:
    selected = pql.selection(query)
    totals = {
        mode: mode_scores(query.galaxy, mode, slots) for mode, slots in selected.items()
    }
    scored = np.max(list(totals.values()), axis=0)
    galaxies = pql.ranked(
        scored, query.galaxy, query.matches, selected if query.observed_only else ()
    )
    galaxies = galaxies[(galaxies == query.galaxy) | np.isfinite(scored[galaxies])]
    forms = pql.galaxy_forms(query.galaxy)
    peaks = pql.slot_peaks(forms)
    rows = PREDICTIONS_STORE.take(galaxies)
    tokens = {
        mode: slots
        for mode, slots in selected.items()
        if mode in IMAGE_MODES or mode in SPECTRUM_MODES
    }
    shown, positions = pql.basket_maps(
        query.galaxy, rows, tokens, pql.selected_peaks(peaks, tokens)
    )
    return SlotResults(
        galaxies,
        scored[galaxies],
        {mode: values[galaxies] for mode, values in totals.items()},
        pql.predicted(selected, galaxies),
        pql.maps(forms, peaks, rows) | shown,
        positions,
    )
