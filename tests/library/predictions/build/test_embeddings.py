from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pytest
import torch
from safetensors.numpy import load_file

from alphauniverse.config import GRAM_NAMES, SEARCH_RANK, artifact, tensor
from alphauniverse.predictions.build import embeddings, grams
from scripts.fixture import forget

GALAXIES = 40
RANK = 5


def test_each_stored_embedding_is_the_best_rank_approximation_of_its_centered_gram(
    tree: Path,
    monkeypatch: pytest.MonkeyPatch,
    fp32_precision: Callable[[object, str], None],
) -> None:
    fp32_precision(torch.backends.cuda.matmul, "tf32")
    monkeypatch.setattr(embeddings, "TOKEN_EMBEDDING_RANK", RANK)

    grams.generate_token_grams()
    embeddings.generate_token_embeddings()
    forget()

    for name in GRAM_NAMES:
        gram = load_file(artifact(f"token_gram_{name}"))["gram"].astype(np.float64)
        found = load_file(artifact(f"token_embedding_{name}"))
        centered = (
            gram - gram.mean(axis=1, keepdims=True) - gram.mean(axis=0) + gram.mean()
        )
        residual = centered - found["queries"] @ found["galleries"].T
        singular_values = found["singular_values"]
        np.testing.assert_allclose(
            (residual**2).sum(),
            (singular_values[RANK:] ** 2).sum(),
            rtol=1e-4,
            err_msg=name,
        )
        for part in ("queries", "galleries"):
            np.testing.assert_allclose(
                (found[part] ** 2).sum(axis=0),
                singular_values[:RANK],
                rtol=1e-4,
                err_msg=name,
            )
        np.testing.assert_allclose(
            found["offsets"], gram.mean(axis=0), rtol=1e-5, err_msg=name
        )
        cut = ds.dataset(artifact(f"token_search_{name}"), format="arrow").to_table()
        for part in ("queries", "galleries"):
            np.testing.assert_array_equal(
                tensor(cut.column(part)), found[part][:, :SEARCH_RANK]
            )
        np.testing.assert_array_equal(tensor(cut.column("offsets")), found["offsets"])


def test_at_full_rank_scores_rank_galaxies_as_a_one_way_gram_does() -> None:
    gram = torch.from_numpy(
        np.random.default_rng(1).standard_normal((GALAXIES, GALAXIES))
    )

    found = embeddings.embedding(gram)

    difference = found["queries"] @ found["galleries"].T + found["offsets"] - gram
    np.testing.assert_allclose(difference - difference[:, :1], 0, atol=1e-9)


def test_the_joint_embedding_is_every_block_scaled_side_by_side(
    tree: Path, galaxies: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(3)
    blocks = {
        f"token_embedding_{name}": (index + 1) * rng.normal(size=(galaxies, 4))
        for index, name in enumerate(GRAM_NAMES)
    }
    monkeypatch.setattr(embeddings, "galleries", blocks.__getitem__)

    embeddings.generate_joint_embedding()
    forget()

    scaled = []
    for block in blocks.values():
        centered = block - block.mean(axis=0)
        scaled.append(centered / np.sqrt((centered**2).sum(axis=1).mean()))
    np.testing.assert_allclose(
        embeddings.joint_embedding(), np.concatenate(scaled, axis=1)
    )
