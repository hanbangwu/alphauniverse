import numpy as np
import pytest

from alphauniverse.config import GRAM_NAMES, SEARCH_RANK
from alphauniverse.predictions.build import embeddings
from tests.products import GALAXIES, Fakes, identifiers, write_tokens

RANK = 3


def test_each_stored_embedding_is_the_best_rank_approximation_of_its_centered_gram(
    products: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stored token embeddings are the best rank-k factorization of the centered gram, and the search tables copy them."""
    monkeypatch.setattr(embeddings, "TOKEN_EMBEDDING_RANK", RANK)
    write_tokens()
    rng = np.random.default_rng(0)
    grams = {name: rng.standard_normal((GALAXIES, GALAXIES)) for name in GRAM_NAMES}
    for name, gram in grams.items():
        products.grams.save(name, gram.astype(np.float32))

    embeddings.generate_token_embeddings()

    for name, gram in grams.items():
        gram = gram.astype(np.float32).astype(np.float64)
        found = products.token_embeddings.parts(name)
        centered = (
            gram - gram.mean(axis=1, keepdims=True) - gram.mean(axis=0) + gram.mean()
        )
        expected = np.linalg.svd(centered, compute_uv=False)
        residual = centered - found["queries"] @ found["galleries"].T
        eigenvalue_error = np.sqrt(GALAXIES * np.finfo(np.float64).eps) * expected[0]
        np.testing.assert_allclose(
            found["singular_values"], expected, atol=eigenvalue_error
        )
        np.testing.assert_allclose(
            (residual**2).sum(), (expected[RANK:] ** 2).sum(), rtol=5e-7, err_msg=name
        )
        np.testing.assert_allclose(found["offsets"], gram.mean(axis=0), rtol=2e-7)
        search = products.token_search.parts(name)
        assert products.token_search.object_ids[name].to_pylist() == identifiers(
            GALAXIES
        )
        for part in ("queries", "galleries", "offsets"):
            np.testing.assert_array_equal(search[part], found[part])


def test_each_joint_embedding_block_is_its_centered_search_galleries_at_unit_mean_square_norm(
    products: Fakes,
) -> None:
    """Each joint embedding block is its centered search galleries scaled to unit mean squared norm."""
    write_tokens()
    rng = np.random.default_rng(3)
    blocks = {
        name: (index + 1)
        * rng.normal(1, 1, (GALAXIES, SEARCH_RANK + 4)).astype(np.float32)
        for index, name in enumerate(GRAM_NAMES)
    }
    for name, block in blocks.items():
        products.token_embeddings.save(name, {"galleries": block})

    embeddings.generate_joint_embedding()

    joint = np.split(embeddings.joint_embedding(), len(GRAM_NAMES), axis=1)
    for found, block in zip(joint, blocks.values(), strict=True):
        np.testing.assert_allclose(found.mean(axis=0), 0, atol=1e-7)
        np.testing.assert_allclose((found**2).sum(axis=1).mean(), 1, rtol=5e-7)
        centered = block[:, :SEARCH_RANK] - block[:, :SEARCH_RANK].mean(axis=0)
        scale = (found * centered).sum() / (centered**2).sum()
        assert scale > 0
        np.testing.assert_allclose(found, scale * centered, atol=1e-7)
