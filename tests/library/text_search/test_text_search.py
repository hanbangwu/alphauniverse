import numpy as np
import pytest

from alphauniverse.build import Build
from alphauniverse.config import MODALITY_MODES, MODES, TEXT_MENUS, WEMM_DIM
from alphauniverse.text_search import text_search as text_search_module
from alphauniverse.text_search.text_search import TextQuery, text_search

MODALITIES = list(MODALITY_MODES)


def entry(galaxy: int, modality: str, score: float, direction: np.ndarray) -> dict:
    return {
        "galaxy": np.array([galaxy], np.int32),
        "modality": np.array([MODALITIES.index(modality)], np.int8),
        "vector": (score * direction)[None].astype(np.float16),
    }


def clusters(entries: list[dict]) -> dict[str, np.ndarray]:
    return {
        name: np.concatenate([found[name] for found in entries]) for name in entries[0]
    }


def test_galaxies_rank_by_their_best_modality_in_the_clusters_searched(
    products: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text search scores each galaxy by its best entry in the probed clusters, keeps each mode's best, and leaves out galaxies only in other clusters."""
    monkeypatch.setattr(text_search_module, "PROBED_CLUSTERS", 1)
    mean = np.zeros(WEMM_DIM, np.float32)
    direction = np.zeros(WEMM_DIM, np.float32)
    direction[0] = 1
    other = np.zeros(WEMM_DIM, np.float32)
    other[1] = 1
    products.text_index.save_master_menu(
        {
            f"{TEXT_MENUS}_centroids": np.stack([direction, other]).astype(np.float16),
            "query_mean": mean,
        }
    )
    products.text_index.save_menus(
        TEXT_MENUS,
        [
            clusters(
                [
                    entry(0, "tok_flux_g", 0.5, direction),
                    entry(0, "tok_flux_r", 2.0, direction),
                    entry(1, "tok_image", 1.0, direction),
                    entry(0, "tok_image_hsc", 0.25, direction),
                ]
            ),
            clusters([entry(2, "tok_image", 9.0, direction)]),
        ],
    )

    found = text_search(
        TextQuery(text="a galaxy", matches=4), lambda _: direction, products.text_index
    )

    assert found.galaxies.tolist() == [0, 1]
    np.testing.assert_allclose(found.scores, [2.0, 1.0])
    expected = np.full((2, len(MODES)), -np.inf)
    expected[0, MODES.index("ls_table")] = 2.0
    expected[0, MODES.index("hsc_image")] = 0.25
    expected[1, MODES.index("ls_image")] = 1.0
    np.testing.assert_allclose(found.modes, expected)
