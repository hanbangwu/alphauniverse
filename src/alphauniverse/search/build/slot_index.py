import math

import faiss
import numpy as np
import torch
from tqdm import tqdm

from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    SEED,
    SLOT_INDEXES,
    WIDTHS,
    device,
)
from alphauniverse.encoding.build import encode
from alphauniverse.predictions.store import PREDICTIONS_STORE
from alphauniverse.search.slot_search import slot_vectors
from alphauniverse.search.store import SLOT_INDEX_STORE

CHUNK = 32
ASSIGNED = 1 << 20


@torch.inference_mode()
def mode_vectors(mode: str, tables: torch.Tensor) -> np.ndarray:
    vectors = np.empty(
        (PREDICTIONS_STORE.count(), WIDTHS[mode], AION_EMBEDDING_DIM), np.float16
    )
    start = 0
    for batch in tqdm(PREDICTIONS_STORE.batches(), desc=mode):
        for offset in range(0, batch.num_rows, CHUNK):
            rows = batch.slice(offset, CHUNK)
            found = slot_vectors(rows, mode, tables)
            vectors[start : start + rows.num_rows] = found.numpy(force=True)
            start += rows.num_rows
    return vectors


def clustered(vectors: np.ndarray) -> faiss.Kmeans:
    clusters = min(len(vectors), int(4 * math.sqrt(len(vectors))))
    kmeans = faiss.Kmeans(
        AION_EMBEDDING_DIM, clusters, spherical=True, gpu=faiss.get_num_gpus()
    )
    sample = np.random.default_rng(SEED).choice(
        len(vectors),
        min(len(vectors), clusters * kmeans.cp.max_points_per_centroid),
        replace=False,
    )
    kmeans.train(vectors[np.sort(sample)].astype(np.float32))
    return kmeans


def write_menus(modality: str, vectors: np.ndarray, slots: np.ndarray) -> np.ndarray:
    flat = vectors.reshape(-1, AION_EMBEDDING_DIM)
    kmeans = clustered(flat)
    labels = np.concatenate(
        [
            kmeans.assign(flat[start : start + ASSIGNED].astype(np.float32))[1]
            for start in range(0, len(flat), ASSIGNED)
        ]
    )
    order = np.argsort(labels, kind="stable")
    bounds = np.cumsum(np.bincount(labels, minlength=kmeans.k))
    with SLOT_INDEX_STORE.menu_writer(modality) as writer:
        for members in np.split(order, bounds[:-1]):
            writer.write(
                members // len(slots), slots[members % len(slots)], flat[members]
            )
    return kmeans.centroids.astype(np.float16)


def generate_slot_index() -> None:
    """Build an inverted file index of every galaxy's slots for each AION modality.

    A slot's vector is AION's token embedding table weighted by the slot's
    predicted token distribution, normalized. Spherical k-means on the GPU,
    when there is one, clusters each modality's vectors into
    ``4 * sqrt(vectors)`` clusters.
    """
    arrays = {}
    embeddings = encode.model().encoder_embeddings
    for mode, modalities in SLOT_INDEXES.items():
        tables = torch.stack(
            [embeddings[modality].token_emb.weight for modality in modalities]
        ).half()
        vectors = mode_vectors(mode, tables.to(device(), torch.float32))
        for index, (modality, table) in enumerate(zip(modalities, tables, strict=True)):
            span = slice(None) if len(modalities) == 1 else slice(index, index + 1)
            arrays[f"{modality}_embedding"] = table.numpy(force=True)
            arrays[f"{modality}_centroids"] = write_menus(
                modality, vectors[:, span], np.arange(WIDTHS[mode])[span]
            )
    SLOT_INDEX_STORE.save_master_menu(arrays)
