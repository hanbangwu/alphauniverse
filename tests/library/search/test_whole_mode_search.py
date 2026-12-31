from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import AION_MODALITIES, tensor
from alphauniverse.encoding.store import observed
from alphauniverse.search import pql, slot_level_search, whole_mode_search
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from alphauniverse.search.artifacts.whole_mode_index import generate_whole_mode_index
from tests.products import (
    GALAXIES,
    every_row,
    fakes,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0
MODES = frozenset({"ls_image", "desi_spectrum", "hsc_table", "redshift"})


@pytest.fixture(scope="module")
def index(shallow: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        generate_whole_mode_index(products)
        yield products


def exhaustive(index: Build, modes: frozenset[str]) -> np.ndarray:
    best = np.full(GALAXIES, -np.inf)
    for mode in modes:
        for modality in AION_MODALITIES[mode]:
            found = every_row(index.whole_mode_index, modality)
            galaxies = found["galaxy"].to_numpy()
            vectors = tensor(found.column("vector")).astype(np.float64)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            similarities = vectors @ vectors[galaxies == GALAXY][0]
            np.maximum.at(best, galaxies, similarities)
    return best


@pytest.fixture
def every_cluster(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(slot_level_search, "PROBED_CLUSTERS", 1 << 20)


@pytest.mark.usefixtures("every_cluster")
def test_probing_every_cluster_scores_each_galaxy_by_its_best_modality(
    index: Build,
) -> None:
    """With every cluster probed, a galaxy's score is the highest cosine similarity of its mean vectors to the query's over the chosen modes' AION modalities, and galaxies rank by it."""
    expected = exhaustive(index, MODES)

    found = whole_mode_search.search(
        pql.ModeQuery(galaxy=GALAXY, modes=MODES, matches=GALAXIES - 1)
    )

    assert found.galaxies[0] == GALAXY
    assert sorted(found.galaxies[1:]) == list(range(1, GALAXIES))
    np.testing.assert_allclose(found.scores, expected[found.galaxies], atol=2e-3)
    assert (np.diff(found.scores[1:]) <= 0).all()


@pytest.mark.usefixtures("every_cluster")
def test_observed_only_drops_galaxies_lacking_a_chosen_survey(index: Build) -> None:
    """Asked for observed galaxies only, the matches all have every chosen survey."""
    found = whole_mode_search.search(
        pql.ModeQuery(
            galaxy=GALAXY, modes=frozenset({"desi_spectrum"}), observed_only=True
        )
    )

    assert len(found.galaxies) > 1
    assert observed(index.tokens, "desi")[found.galaxies[1:]].all()


def test_a_galaxy_not_in_the_clusters_read_is_not_a_match(
    index: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only galaxies in the clusters read are matches, each with its own maps, and the query stays first even if it is not in them."""
    every = every_row(index.whole_mode_index, "tok_z")
    read = every.filter(pa.array(np.isin(every["galaxy"].to_numpy(), (2, 4))))
    monkeypatch.setattr(index.whole_mode_index, "menus", lambda *_: read)

    found = whole_mode_search.search(
        pql.ModeQuery(galaxy=GALAXY, modes=frozenset({"redshift"}))
    )

    assert found.galaxies[0] == GALAXY
    assert sorted(found.galaxies[1:]) == [2, 4]
    forms = pql.galaxy_forms(GALAXY)
    for place, galaxy in enumerate(found.galaxies.tolist()):
        expected = pql.maps(
            forms, pql.slot_peaks(forms), pql.match_rows(np.array([galaxy]))
        )
        for mode, values in expected.items():
            np.testing.assert_allclose(found.maps[mode][place], values[0], rtol=1e-4)
