import math
from collections.abc import Callable

import faiss
import numpy as np
import torch
from tqdm import tqdm

from alphauniverse.config import QUERY_COLUMNS, SEED
from alphauniverse.encoding.artifacts import encode
from alphauniverse.predictions.store import PredictionRows, Predictions
from alphauniverse.search.store import VectorIndex

CHUNK = 32
ASSIGNED = 1 << 20


def embedding_tables(modalities: tuple[str, ...]) -> torch.Tensor:
    embeddings = encode.model().encoder_embeddings
    return torch.stack(
        [embeddings[modality].token_emb.weight for modality in modalities]
    ).half()


@torch.inference_mode()
def every_galaxy(
    store: Predictions,
    mode: str,
    vectors: Callable[[PredictionRows], torch.Tensor],
    found: np.ndarray,
) -> np.ndarray:
    """Write every galaxy's ``vectors`` in a mode into ``found``, in galaxy order."""
    start = 0
    for batch in tqdm(store.batches(QUERY_COLUMNS[mode])):
        for offset in range(0, batch.num_rows, CHUNK):
            rows = batch.slice(offset, CHUNK)
            found[start : start + rows.num_rows] = vectors(rows).numpy(force=True)
            start += rows.num_rows
    return found


def clustered(vectors: np.ndarray) -> faiss.Kmeans:
    clusters = min(len(vectors), int(4 * math.sqrt(len(vectors))))
    kmeans = faiss.Kmeans(
        vectors.shape[1], clusters, spherical=True, gpu=faiss.get_num_gpus()
    )
    sample = np.random.default_rng(SEED).choice(
        len(vectors),
        min(len(vectors), clusters * kmeans.cp.max_points_per_centroid),
        replace=False,
    )
    kmeans.train(vectors[np.sort(sample)].astype(np.float32))
    return kmeans


def write_menus(
    store: VectorIndex,
    modality: str,
    directions: np.ndarray,
    columns: dict[str, np.ndarray],
) -> np.ndarray:
    """Cluster unit ``directions`` and write ``columns``' rows, in cluster order.

    Returns the centroids, ``float16``.
    """
    kmeans = clustered(directions)
    labels = np.concatenate(
        [
            kmeans.assign(directions[start : start + ASSIGNED].astype(np.float32))[1]
            for start in range(0, len(directions), ASSIGNED)
        ]
    )
    order = np.argsort(labels, kind="stable")
    bounds = np.cumsum(np.bincount(labels, minlength=kmeans.k))
    store.save_menus(
        modality,
        (
            {name: values[members] for name, values in columns.items()}
            for members in np.split(order, bounds[:-1])
        ),
    )
    return kmeans.centroids.astype(np.float16)
