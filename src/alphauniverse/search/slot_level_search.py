from functools import cache
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from alphauniverse.config import (
    AION_MODALITIES,
    IMAGE_MODES,
    PROBED_CLUSTERS,
    QUERY_COLUMNS,
    SPECTRUM_MODES,
    device,
    galaxy_count,
    tensor,
)
from alphauniverse.data import data
from alphauniverse.predictions.store import (
    Basis,
    PredictionRows,
    dense_image_tokens,
    distributions,
    fitted_basis,
    spectrum_token_coefficients,
)
from alphauniverse.search import pql
from alphauniverse.search.store import VectorIndex


class SlotResults(NamedTuple):
    galaxies: np.ndarray
    scores: np.ndarray
    sums: dict[str, np.ndarray]
    predicted: list[list[str]]
    maps: dict[str, np.ndarray]
    positions: dict[str, np.ndarray]


def slot_embeddings(
    rows: PredictionRows, mode: str, tables: torch.Tensor, basis: Basis
) -> torch.Tensor:
    """Each galaxy's slot embeddings in a mode: AION's token embeddings, weighted
    by the slot's predicted token distribution.

    ``tables`` holds one embedding table for every slot, or one per slot.
    """
    if mode in IMAGE_MODES:
        found = dense_image_tokens(rows, IMAGE_MODES[mode], slice(None))
    elif mode in SPECTRUM_MODES:
        found = distributions(
            mode,
            spectrum_token_coefficients(rows, SPECTRUM_MODES[mode], slice(None)),
            basis,
        )
    else:
        found = rows.table_values(mode)
    probabilities = torch.from_numpy(found).to(tables)
    if len(tables) == 1:
        return probabilities @ tables[0]
    return torch.einsum("bsv,svd->bsd", probabilities, tables)


def covered(mode: str, index: int, slots: np.ndarray) -> np.ndarray:
    return slots if len(AION_MODALITIES[mode]) == 1 else slots[slots == index]


@cache
def master_menu(store: VectorIndex) -> dict[str, torch.Tensor]:
    return {
        name: torch.from_numpy(values).to(device(), torch.float32)
        for name, values in store.master_menu().items()
    }


def tables(mode: str) -> torch.Tensor:
    return torch.stack(
        [
            master_menu(data().slot_index)[f"{modality}_embedding"]
            for modality in AION_MODALITIES[mode]
        ]
    )


def matched(
    store: VectorIndex, modality: str, queries: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Each row read near unit ``queries`` and its best cosine similarity to any of them."""
    centroids = master_menu(store)[f"{modality}_centroids"]
    probed = (queries @ centroids.T).topk(min(PROBED_CLUSTERS, len(centroids))).indices
    menus = store.menus(modality, probed.unique().tolist())
    vectors = torch.tensor(
        tensor(menus.column("vector")), dtype=queries.dtype, device=queries.device
    )
    best = (F.normalize(vectors, dim=-1) @ queries.T).amax(dim=1)
    return menus.column("galaxy").to_numpy(), best.numpy(force=True)


def mode_scores(galaxy: int, mode: str, slots: np.ndarray) -> np.ndarray:
    queries = F.normalize(
        slot_embeddings(
            data().predictions.take([galaxy], QUERY_COLUMNS[mode]),
            mode,
            tables(mode),
            fitted_basis(data().predictions),
        )[0],
        dim=-1,
    )
    best = np.full(galaxy_count(), -np.inf, np.float32)
    for index, modality in enumerate(AION_MODALITIES[mode]):
        if len(chosen := covered(mode, index, slots)):
            galaxies, found = matched(
                data().slot_index, modality, queries[torch.from_numpy(chosen)]
            )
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
    rows = pql.match_rows(galaxies)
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
