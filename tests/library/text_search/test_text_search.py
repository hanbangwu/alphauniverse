from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import torch
from safetensors.numpy import load_file

from alphauniverse.config import WEMM_DIM, artifact, tensor
from alphauniverse.text_search.text_search import TextQuery, text_search


def test_galaxies_rank_by_their_mean_cosine_and_each_mode_s_contribution_sums_to_its_lead(
    tree: Path,
) -> None:
    query = np.random.default_rng(0).standard_normal(WEMM_DIM).astype(np.float32)
    found = text_search(TextQuery(text="a galaxy", matches=5), lambda _: query)

    stored = ds.dataset(artifact("text_vectors"), format="arrow").to_table()
    modes = tensor(stored.column("vectors")).astype(np.float64)
    direction = query - load_file(artifact("text_query_mean"))["query_mean"]
    direction /= np.linalg.norm(direction)
    expected = modes.sum(axis=1) @ direction
    order = np.argsort(-expected)[:5]
    np.testing.assert_array_equal(found.galaxies.numpy(), order)
    np.testing.assert_allclose(found.scores.numpy(), expected[order], rtol=1e-4)
    torch.testing.assert_close(
        found.contributions.sum(dim=1),
        found.scores - float(expected.mean()),
        rtol=1e-4,
        atol=1e-5,
    )
