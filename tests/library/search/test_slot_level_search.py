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
    every_row,
    fakes,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0
SELECTION = {"ls_image": (17, 300), "desi_spectrum": (40,), "table_values": (2, 15)}


@pytest.fixture(scope="module")
def index(shallow: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        yield products


def exhaustive(index: Build, mode: str, slots: np.ndarray) -> np.ndarray:
    best = np.full(GALAXIES, -np.inf)
    for column, modality in enumerate(AION_MODALITIES[mode]):
        found = every_row(index.slot_index, modality)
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
    """With every cluster probed, a galaxy scores in each mode the highest similarity between any selected slot and any of its slots in the same AION modality, and galaxies rank by their best mode."""
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1 << 20)
    query = pql.Query(galaxy=GALAXY, **SELECTION, matches=GALAXIES - 1)
    expected = {
        mode: exhaustive(index, mode, slots)
        for mode, slots in pql.selection(query).items()
    }

    found = slot_level_search.search(query)

    assert found.galaxies[0] == GALAXY
    assert sorted(found.galaxies[1:]) == list(range(1, GALAXIES))
    assert found.sums.keys() == {"ls_image", "desi_spectrum", "ls_table", "hsc_table"}
    for mode, scores in expected.items():
        np.testing.assert_allclose(
            found.sums[mode], scores[found.galaxies], atol=1e-3, err_msg=mode
        )
    np.testing.assert_allclose(
        found.scores, np.max(list(expected.values()), axis=0)[found.galaxies], atol=1e-3
    )
    assert (np.diff(found.scores[1:]) <= 0).all()


def test_each_match_s_maps_are_its_own_with_selected_modes_against_the_selection(
    index: Build,
) -> None:
    """A match's maps compare its own predictions with the query's, slot by slot, except in the selected image and spectrum modes, where they show its best agreement with any selected slot."""
    query = pql.Query(galaxy=GALAXY, **SELECTION)

    found = slot_level_search.search(query)

    forms = pql.galaxy_forms(GALAXY)
    peaks = pql.slot_peaks(forms)
    tokens = {
        mode: slots
        for mode, slots in pql.selection(query).items()
        if mode in ("ls_image", "desi_spectrum")
    }
    assert len(found.galaxies) > 1
    for place, galaxy in enumerate(found.galaxies.tolist()):
        rows = pql.match_rows(np.array([galaxy]))
        shown, positions = pql.basket_maps(
            GALAXY, rows, tokens, pql.selected_peaks(peaks, tokens)
        )
        for mode, expected in (pql.maps(forms, peaks, rows) | shown).items():
            np.testing.assert_allclose(
                found.maps[mode][place], expected[0], rtol=1e-4, atol=1e-6, err_msg=mode
            )
        assert found.positions.keys() == positions.keys()
        for mode, expected in positions.items():
            np.testing.assert_array_equal(found.positions[mode][place], expected[0])


def test_only_the_clusters_nearest_each_selected_slot_are_read(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With one cluster probed, a modality's menus are read only at the clusters whose centroids are most similar to its selected slots."""
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1)
    vectors = every_row(index.slot_index, "tok_image")
    read = {}
    menus = index.slot_index.menus

    def recorded(modality: str, clusters: list[int]) -> pa.Table:
        read[modality] = clusters
        return menus(modality, clusters)

    monkeypatch.setattr(index.slot_index, "menus", recorded)

    slot_level_search.search(pql.Query(galaxy=GALAXY, ls_image=(17, 300)))

    own = (vectors["galaxy"].to_numpy() == GALAXY) & np.isin(
        vectors["slot"].to_numpy(), (17, 300)
    )
    centroids = index.slot_index.master_menu()["tok_image_centroids"].astype(np.float32)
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


def test_a_galaxy_with_no_slot_in_the_clusters_read_is_not_a_match(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fewer matches come back than asked for when the clusters read hold fewer galaxies, and the query stays first even if it is not in them."""
    every = every_row(index.slot_index, "tok_z")
    read = every.filter(pa.array(np.isin(every["galaxy"].to_numpy(), (2, 4))))
    monkeypatch.setattr(index.slot_index, "menus", lambda *_: read)

    found = slot_level_search.search(pql.Query(galaxy=GALAXY, table_values=(0,)))

    assert found.galaxies[0] == GALAXY
    assert sorted(found.galaxies[1:]) == [2, 4]
    assert len(found.scores) == len(found.predicted) == 3
