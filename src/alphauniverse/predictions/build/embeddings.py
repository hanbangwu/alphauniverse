import numpy as np
import pyarrow as pa
import torch
from safetensors import safe_open
from safetensors.numpy import load_file
from safetensors.torch import save_file
from tqdm import tqdm

from alphauniverse.config import (
    GRAM_NAMES,
    SEARCH_RANK,
    TOKEN_EMBEDDING_RANK,
    artifact,
    device,
    replacing,
    save_table,
    tensor,
    tensor_array,
)
from alphauniverse.encoding.store import object_ids, source

BATCH = 1024


def loaded(role: str, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    with safe_open(artifact(role), framework="pt") as stored:
        found = stored.get_slice("gram")
        gram = torch.empty(found.get_shape(), dtype=dtype, device=device())
        for start in range(0, len(gram), BATCH):
            rows = slice(start, start + BATCH)
            gram[rows] = found[rows]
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


def saved(role: str, found: dict[str, torch.Tensor]) -> None:
    singular_values = found.pop("singular_values")
    with replacing(artifact(role)) as path:
        save_file(
            {
                "singular_values": singular_values,
                **{part: values.float().contiguous() for part, values in found.items()},
            },
            path,
        )


def generate_token_embeddings() -> None:
    for name in tqdm(GRAM_NAMES, desc="token embeddings"):
        saved(f"token_embedding_{name}", embedding(loaded(f"token_gram_{name}")))
    generate_token_search()


def generate_token_search() -> None:
    for name in GRAM_NAMES:
        found = load_file(artifact(f"token_embedding_{name}"))
        save_table(
            artifact(f"token_search_{name}"),
            pa.table(
                {
                    "object_id": object_ids(),
                    "queries": tensor_array(found["queries"][:, :SEARCH_RANK]),
                    "galleries": tensor_array(found["galleries"][:, :SEARCH_RANK]),
                    "offsets": found["offsets"],
                }
            ),
        )


def galleries(role: str) -> np.ndarray:
    with safe_open(artifact(role), framework="np") as found:
        return found.get_slice("galleries")[:, :SEARCH_RANK]


def scaled(block: np.ndarray) -> np.ndarray:
    centered = block - block.mean(axis=0)
    return centered / np.sqrt((centered**2).sum(axis=1).mean())


def generate_joint_embedding() -> None:
    joint = np.concatenate(
        [scaled(galleries(f"token_embedding_{name}")) for name in GRAM_NAMES], axis=1
    )
    save_table(
        artifact("joint_embedding"),
        pa.table({"object_id": object_ids(), "embedding": tensor_array(joint)}),
    )


def joint_embedding() -> np.ndarray:
    return tensor(source("joint_embedding").to_table().column("embedding"))
