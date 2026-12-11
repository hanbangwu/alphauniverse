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
    fakes,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0
MODES = frozenset({"ls_image", "desi_spectrum", "hsc_table"})


@pytest.fixture(scope="module")
def index(random_weights: None) -> Iterator[Build]:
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
            found = pa.Table.from_batches(index.whole_mode_index.batches[modality])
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
