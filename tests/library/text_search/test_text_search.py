import numpy as np
import pyarrow as pa
import torch

from alphauniverse.build import Build
from alphauniverse.config import MODES, WEMM_DIM
from alphauniverse.text_search.text_search import TextQuery, text_search
from tests.products import GALAXIES, identifiers


def test_galaxies_rank_by_their_mean_cosine_and_each_mode_s_contribution_sums_to_its_lead(
    products: Build,
) -> None:
    """Text search ranks by the stored vectors against the centered query, and contributions sum to the lead over the mean."""
    rng = np.random.default_rng(0)
    modes = rng.standard_normal((GALAXIES, len(MODES), WEMM_DIM), np.float32)
    mean = rng.standard_normal(WEMM_DIM, np.float32)
    query = rng.standard_normal(WEMM_DIM, np.float32)
    products.text_vectors.save_vectors(pa.array(identifiers(GALAXIES)), modes)
    products.text_vectors.save_query_mean(mean)

    found = text_search(
        TextQuery(text="a galaxy", matches=4), lambda _: query, products.text_vectors
    )

    direction = (query - mean) / np.linalg.norm(query - mean)
    expected = modes.sum(axis=1).astype(np.float64) @ direction
    order = np.argsort(-expected)[:4]
    np.testing.assert_array_equal(found.galaxies.numpy(), order)
    np.testing.assert_allclose(found.scores.numpy(), expected[order], rtol=2e-6)
    torch.testing.assert_close(
        found.contributions.sum(dim=1),
        found.scores - float(expected.mean()),
        rtol=5e-6,
        atol=5e-6,
    )
