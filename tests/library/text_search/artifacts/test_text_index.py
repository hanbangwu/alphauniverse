import numpy as np
import pyarrow as pa
import pytest
import torch

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    MODALITY_MODES,
    TEXT_MENUS,
    WEMM_DIM,
    device,
    tensor,
)
from alphauniverse.text_search.artifacts import text_index, text_projector
from tests.products import GALAXIES, write_tokens


def test_calibrated_scores_lead_the_average_galaxy_with_unit_spread() -> None:
    """In every modality, calibrated scores against the directions average zero over galaxies and have unit standard deviation."""
    rng = np.random.default_rng(0)
    vectors = (
        rng.standard_normal((50, 3, 6)) * [[[1.0], [5.0], [0.1]]]
        + [[[0.0], [2.0], [-1.0]]]
    ).astype(np.float16)
    directions = rng.standard_normal((20, 6))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    found = text_index.calibrated(vectors, directions).astype(np.float64)

    for modality in range(3):
        scores = found[:, modality] @ directions.T
        np.testing.assert_allclose(scores.mean(axis=0), 0, atol=5e-3)
        np.testing.assert_allclose(scores.std(), 1, rtol=5e-3)


@pytest.fixture
def indexed(
    products: Build, monkeypatch: pytest.MonkeyPatch
) -> tuple[Build, np.ndarray]:
    monkeypatch.setattr(text_projector, "GALAXIES", 2)
    monkeypatch.setattr(text_index, "GALAXIES", 2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    means = rng.standard_normal((GALAXIES, len(MODALITY_MODES), AION_EMBEDDING_DIM))
    network = text_projector.TextProjector()
    network.standardize(torch.from_numpy(means).float())
    products.text_projector.save(
        {name: value.numpy() for name, value in network.state_dict().items()}
    )
    products.whole_mode_index.save_master_menu(
        {f"{modality}_centroids": np.zeros((2, 1)) for modality in MODALITY_MODES}
    )
    for position, modality in enumerate(MODALITY_MODES):
        order = rng.permutation(GALAXIES)
        products.whole_mode_index.save_menus(
            modality,
            [
                {"galaxy": part, "vector": means[part, position].astype(np.float16)}
                for part in np.array_split(order, 2)
            ],
        )
    write_tokens(products.tokens)
    queries = rng.standard_normal((6, WEMM_DIM)).astype(np.float32)
    monkeypatch.setattr(
        text_index, "generic_queries", lambda: [str(index) for index in range(6)]
    )
    monkeypatch.setattr(
        text_index,
        "embed_queries",
        lambda texts: queries[[int(text) for text in texts]],
    )
    text_index.generate_text_index(products)
    return products, queries


def test_every_galaxy_s_every_modality_is_in_the_index_once(
    indexed: tuple[Build, np.ndarray],
) -> None:
    """The text index holds each galaxy's vector in each AION modality exactly once."""
    indexed, _ = indexed
    menus = pa.Table.from_batches(indexed.text_index.batches[TEXT_MENUS])
    pairs = sorted(
        zip(menus["galaxy"].to_pylist(), menus["modality"].to_pylist(), strict=True)
    )

    assert pairs == [
        (galaxy, modality)
        for galaxy in range(GALAXIES)
        for modality in range(len(MODALITY_MODES))
    ]


def test_a_galaxy_s_stored_vectors_do_not_depend_on_its_batch(
    indexed: tuple[Build, np.ndarray],
) -> None:
    """A galaxy's stored vectors are its calibrated text vectors, whichever batch computed them."""
    indexed, queries = indexed
    menus = pa.Table.from_batches(indexed.text_index.batches[TEXT_MENUS])
    stored = np.empty((GALAXIES, len(MODALITY_MODES), WEMM_DIM), np.float16)
    stored[menus["galaxy"].to_numpy(), menus["modality"].to_numpy()] = tensor(
        menus["vector"]
    )
    mean = queries.mean(axis=0)
    directions = queries - mean
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    network = text_projector.stored_projector(indexed.text_projector)
    means = torch.from_numpy(
        np.stack(
            [
                tensor(
                    pa.Table.from_batches(
                        indexed.whole_mode_index.batches[modality]
                    ).sort_by("galaxy")["vector"]
                )
                for modality in MODALITY_MODES
            ],
            axis=1,
        )
    ).to(device())
    alone = (
        text_projector.modality_vectors(network, means).cpu().numpy().astype(np.float16)
    )
    expected = text_index.calibrated(alone, directions)

    np.testing.assert_allclose(stored, expected, rtol=1e-2, atol=1e-2)
    np.testing.assert_allclose(
        indexed.text_index.master_menu()["query_mean"], mean, rtol=1e-6
    )
