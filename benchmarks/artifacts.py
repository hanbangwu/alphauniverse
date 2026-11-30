from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from safetensors import safe_open
from safetensors.numpy import load_file

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    GRAM_NAMES,
    WEMM_DIM,
    device,
    downloaded,
)
from modal_app import CACHE_PATH

BENCHMARK_ARTIFACTS: dict[str, str] = {
    "pairs_image": "parquet",
    "pairs_spectrum": "parquet",
    **{f"data_gram_{name}": "npy" for name in GRAM_NAMES},
    **{f"aion_prediction_gram_{name}": "npy" for name in GRAM_NAMES},
    "observed_reference": "npz",
    **{f"aion_prediction_embedding_{name}": "npz" for name in GRAM_NAMES},
}
PAIRS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("aion", pa.list_(pa.float32(), AION_EMBEDDING_DIM)),
        pa.field("wemm", pa.list_(pa.float32(), WEMM_DIM)),
    ]
)
LOAD_BATCH = 1024


def benchmark_artifact(role: str) -> Path:
    return Path(CACHE_PATH) / f"{role}.{BENCHMARK_ARTIFACTS[role]}"


def any_artifact(role: str) -> Path:
    return benchmark_artifact(role) if role in BENCHMARK_ARTIFACTS else downloaded(role)


def arrays(role: str) -> dict[str, np.ndarray]:
    path = any_artifact(role)
    if path.suffix == ".npz":
        with np.load(path) as stored:
            return dict(stored)
    return load_file(path)


def gram_rows(role: str, galaxies: np.ndarray) -> np.ndarray:
    path = any_artifact(role)
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")[galaxies]
    with safe_open(path, framework="np") as found:
        stored = found.get_slice("gram")
        return np.stack([stored[row : row + 1][0] for row in galaxies.tolist()])


def missing(roles: list[str]) -> bool:
    return not all(benchmark_artifact(role).exists() for role in roles)


def benchmark_loaded(role: str, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    stored = np.load(benchmark_artifact(role), mmap_mode="r")
    found = torch.empty(stored.shape, dtype=dtype, device=device())
    for start in range(0, len(stored), LOAD_BATCH):
        rows = slice(start, start + LOAD_BATCH)
        found[rows] = torch.tensor(stored[rows], device=found.device)
    return found
