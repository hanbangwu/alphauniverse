from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import AION_MODALITIES, tensor
from alphauniverse.encoding.store import observed
from alphauniverse.search import pql, slot_level_search
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from tests.products import (
    GALAXIES,
    fakes,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0
SELECTION = {"ls_image": (17, 300), "desi_spectrum": (40,), "table_values": (2, 15)}


@pytest.fixture(scope="module")
def index(random_weights: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        yield products


def exhaustive(index: Build, selected: dict[str, np.ndarray]) -> np.ndarray:
    best = np.full(GALAXIES, -np.inf)
    for mode, slots in selected.items():
        for column, modality in enumerate(AION_MODALITIES[mode]):
            found = pa.Table.from_batches(index.slot_index.batches[modality])
            galaxies = found["galaxy"].to_numpy()
            own = (galaxies == GALAXY) & np.isin(found["slot"].to_numpy(), slots)
            if len(AION_MODALITIES[mode]) > 1:
                own &= found["slot"].to_numpy() == column
            vectors = tensor(found.column("vector")).astype(np.float32)
            similarities = (vectors @ vectors[own].T).max(axis=1, initial=-np.inf)
            np.maximum.at(best, galaxies, similarities)
    return best


def test_probing_every_cluster_scores_each_galaxy_by_its_best_slot_similarity(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every cluster probed, a galaxy's score is the highest similarity between any selected slot and any of its slots in the same AION modality, and galaxies rank by it."""
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1 << 20)
    query = pql.Query(galaxy=GALAXY, **SELECTION, matches=GALAXIES - 1)
    expected = exhaustive(index, pql.selection(query))

    found = slot_level_search.search(query)

    assert found.galaxies[0] == GALAXY
    assert sorted(found.galaxies[1:]) == list(range(1, GALAXIES))
    np.testing.assert_allclose(found.scores, expected[found.galaxies], atol=1e-3)
    assert (np.diff(found.scores[1:]) <= 0).all()


def test_only_the_clusters_nearest_each_selected_slot_are_read(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one cluster probed, a modality's menus are read only at the clusters whose centroids are most similar to its selected slots."""
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1)
    read = {}
    menus = index.slot_index.menus

    def recorded(modality: str, clusters: list[int]) -> pa.Table:
        read[modality] = clusters
        return menus(modality, clusters)

    monkeypatch.setattr(index.slot_index, "menus", recorded)

    slot_level_search.search(pql.Query(galaxy=GALAXY, ls_image=(17, 300)))

    vectors = pa.Table.from_batches(index.slot_index.batches["tok_image"])
    own = (vectors["galaxy"].to_numpy() == GALAXY) & np.isin(
        vectors["slot"].to_numpy(), (17, 300)
    )
    centroids = index.slot_index.arrays["tok_image_centroids"].astype(np.float32)
    nearest = tensor(vectors.column("vector"))[own].astype(np.float32) @ centroids.T
    assert read.keys() == {"tok_image"}
    assert sorted(read["tok_image"]) == sorted(set(nearest.argmax(axis=1).tolist()))


def test_observed_only_drops_galaxies_lacking_a_selected_survey(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked for observed galaxies only, the matches all have every selected survey."""
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1 << 20)

    found = slot_level_search.search(
        pql.Query(galaxy=GALAXY, desi_spectrum=(40,), observed_only=True)
    )

    assert len(found.galaxies) > 1
    assert observed(index.tokens, "desi")[found.galaxies[1:]].all()
