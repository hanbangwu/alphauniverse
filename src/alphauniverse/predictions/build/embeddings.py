from typing import Protocol

import numpy as np
import pyarrow as pa
import torch
from tqdm import tqdm

from alphauniverse.config import (
    GRAM_NAMES,
    SEARCH_RANK,
    TOKEN_EMBEDDING_RANK,
    device,
    load_arrays,
    save_arrays,
    save_table,
    stored_table,
    tensor,
    tensor_array,
)
from alphauniverse.encoding.store import object_ids
from alphauniverse.predictions.build.grams import GRAMS_STORE
from alphauniverse.predictions.whole_mode import TOKEN_SEARCH_STORE


class TokenEmbeddings(Protocol):
    """Each gram's factorization, in ``tokens`` order."""

    def parts(self, name: str) -> dict[str, np.ndarray]:
        """A gram's ``queries`` and ``galleries`` (``float32``, galaxies × rank),
        ``offsets`` (``float32``) and ``singular_values`` (``float64``)."""
        ...

    def save(self, name: str, parts: dict[str, np.ndarray]) -> None: ...


class TokenEmbeddingFiles:
    def parts(self, name: str) -> dict[str, np.ndarray]:
        return load_arrays(f"token_embedding_{name}")

    def save(self, name: str, parts: dict[str, np.ndarray]) -> None:
        save_arrays(f"token_embedding_{name}", parts)


class JointEmbedding(Protocol):
    """Every galaxy's joint embedding, in ``tokens`` order."""

    def embedding(self) -> np.ndarray:
        """``float32``, galaxies × (``SEARCH_RANK`` × the number of grams)."""
        ...

    def save(self, object_ids: pa.Array, embedding: np.ndarray) -> None: ...


class JointEmbeddingFiles:
    def embedding(self) -> np.ndarray:
        return tensor(stored_table("joint_embedding").to_table().column("embedding"))

    def save(self, object_ids: pa.Array, embedding: np.ndarray) -> None:
        save_table(
            "joint_embedding",
            pa.table({"object_id": object_ids, "embedding": tensor_array(embedding)}),
        )


TOKEN_EMBEDDINGS_STORE: TokenEmbeddings = TokenEmbeddingFiles()
JOINT_EMBEDDING_STORE: JointEmbedding = JointEmbeddingFiles()

BATCH = 1024


def loaded(name: str, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    found = GRAMS_STORE.gram(name)
    gram = torch.empty(found.shape, dtype=dtype, device=device())
    for start in range(0, len(gram), BATCH):
        rows = slice(start, start + BATCH)
        gram[rows] = torch.from_numpy(found[rows])
    return gram


def centered(gram: torch.Tensor) -> torch.Tensor:
    return gram - gram.mean(dim=1, keepdim=True) - gram.mean(dim=0) + gram.mean()


def embedding(gram: torch.Tensor) -> dict[str, torch.Tensor]:
    matrix = centered(gram)
    values, vectors = torch.linalg.eigh(matrix.T @ matrix)
    singular_values = values.flip(0).clamp_min(0).sqrt()
    rank = min(TOKEN_EMBEDDING_RANK, len(gram) - 1)
    right = vectors[:, -rank:].flip(1)
    scale = singular_values[:rank].sqrt()
    return {
        "queries": matrix @ right / scale,
        "galleries": right * scale,
        "offsets": gram.mean(dim=0),
        "singular_values": singular_values,
    }


def saved(name: str, found: dict[str, torch.Tensor]) -> None:
    singular_values = found.pop("singular_values")
    TOKEN_EMBEDDINGS_STORE.save(
        name,
        {
            "singular_values": singular_values.cpu().numpy(),
            **{part: values.float().cpu().numpy() for part, values in found.items()},
        },
    )


def generate_token_embeddings() -> None:
    for name in tqdm(GRAM_NAMES, desc="token embeddings"):
        saved(name, embedding(loaded(name)))
    generate_token_search()


def generate_token_search() -> None:
    for name in GRAM_NAMES:
        found = TOKEN_EMBEDDINGS_STORE.parts(name)
        TOKEN_SEARCH_STORE.save(
            name,
            object_ids(),
            {
                "queries": found["queries"][:, :SEARCH_RANK],
                "galleries": found["galleries"][:, :SEARCH_RANK],
                "offsets": found["offsets"],
            },
        )


def galleries(name: str) -> np.ndarray:
    return TOKEN_EMBEDDINGS_STORE.parts(name)["galleries"][:, :SEARCH_RANK]


def scaled(block: np.ndarray) -> np.ndarray:
    centered = block - block.mean(axis=0)
    return centered / np.sqrt((centered**2).sum(axis=1).mean())


def generate_joint_embedding() -> None:
    joint = np.concatenate([scaled(galleries(name)) for name in GRAM_NAMES], axis=1)
    JOINT_EMBEDDING_STORE.save(object_ids(), joint)


def joint_embedding() -> np.ndarray:
    return JOINT_EMBEDDING_STORE.embedding()
