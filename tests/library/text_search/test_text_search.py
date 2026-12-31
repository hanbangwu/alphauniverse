import numpy as np
import pytest

from alphauniverse.build import Build
from alphauniverse.config import MODALITY_MODES, MODES, TEXT_MENUS, WEMM_DIM
from alphauniverse.text_search import text_search as text_search_module
from alphauniverse.text_search.text_search import (
    TextQuery,
    TextResults,
    text_search,
)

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
    """The query less the generic queries' mean, at unit length, is scored against the clusters nearest it: each galaxy by its best entry there, keeping each mode's best, without galaxies only in other clusters."""
    monkeypatch.setattr(text_search_module, "PROBED_CLUSTERS", 1)
    direction, other = np.eye(WEMM_DIM, dtype=np.float32)[:2]
    mean = 5 * other
    products.text_index.save_master_menu(
        {
            f"{TEXT_MENUS}_centroids": np.stack([other, direction]).astype(np.float16),
            "query_mean": mean,
        }
    )
    products.text_index.save_menus(
        TEXT_MENUS,
        [
            clusters([entry(2, "tok_image", 9.0, direction)]),
            clusters(
                [
                    entry(3, "tok_z", -1.0, direction),
                    entry(0, "tok_flux_g", 0.5, direction),
                    entry(0, "tok_flux_r", 2.0, direction),
                    entry(1, "tok_image", 1.0, direction),
                    entry(0, "tok_image_hsc", 0.25, direction),
                ]
            ),
        ],
    )

    def search(matches: int) -> TextResults:
        return text_search(
            TextQuery(text="a galaxy", matches=matches),
            lambda _: mean + 3 * direction,
            products.text_index,
        )

    found = search(4)

    assert found.galaxies.tolist() == [0, 1, 3]
    np.testing.assert_allclose(found.scores, [2.0, 1.0, -1.0])
    expected = np.full((3, len(MODES)), -np.inf)
    expected[0, MODES.index("ls_table")] = 2.0
    expected[0, MODES.index("hsc_image")] = 0.25
    expected[1, MODES.index("ls_image")] = 1.0
    expected[2, MODES.index("redshift")] = -1.0
    np.testing.assert_allclose(found.modes, expected)
    assert search(1).galaxies.tolist() == [0]


def test_a_query_is_embedded_after_the_search_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The text model is told what it searches: every query it embeds follows the search prefix."""
    given = []

    class Model:
        def encode_query(
            self, texts: list[str], normalize_embeddings: bool
        ) -> np.ndarray:
            given.extend(texts)
            return np.arange(len(texts))[:, None]

    monkeypatch.setattr(text_search_module, "text_model", Model)

    found = text_search_module.embed_query("a red galaxy")

    assert given == [
        "Search galaxy spectra, images and catalog measurements for: a red galaxy"
    ]
    assert found.shape == (1,)
