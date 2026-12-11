from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import torch

from alphauniverse.config import (
    MODALITY_MODES,
    TEXT_MENUS,
    WEMM_DIM,
    device,
)
from alphauniverse.search.artifacts.menus import write_menus
from alphauniverse.search.artifacts.whole_mode_index import stored_means
from alphauniverse.text_search.artifacts.text_projector import (
    GALAXIES,
    modality_vectors,
    stored_projector,
)
from alphauniverse.text_search.text_search import embed_queries, query_directions

if TYPE_CHECKING:
    from alphauniverse.build import Build

FRAMES = {
    "everything": "{}",
    "images": "an image of {}",
    "spectra": "the spectrum of {}",
    "catalogs": "the photometry of {}",
}
ADJECTIVES = (
    "",
    "bright",
    "faint",
    "red",
    "blue",
    "massive",
    "small",
    "large",
    "nearby",
    "distant",
    "dusty",
    "star-forming",
    "quiescent",
    "compact",
)
SUBJECTS = (
    "galaxy",
    "spiral galaxy",
    "elliptical galaxy",
    "disk galaxy",
    "irregular galaxy",
    "dwarf galaxy",
    "lenticular galaxy",
    "barred spiral galaxy",
    "pair of merging galaxies",
    "edge-on galaxy",
    "face-on spiral galaxy",
    "starburst galaxy",
    "quasar host galaxy",
    "cluster galaxy",
    "low surface brightness galaxy",
)
SUFFIXES = (
    "",
    " with spiral arms",
    " with a bright bulge",
    " with a central bar",
    " with tidal tails",
    " with strong emission lines",
    " with an old stellar population",
    " at high redshift",
    " at low redshift",
    " with a dust lane",
    " with a close companion",
    " with an active nucleus",
)


def generic_queries() -> list[str]:
    phrases = (
        f"{adjective} {subject}".strip()
        for adjective, subject in product(ADJECTIVES, SUBJECTS)
    )
    nouns = [("an " if phrase[0] in "aeiou" else "a ") + phrase for phrase in phrases]
    return [
        frame.format(noun + suffix)
        for frame, noun, suffix in product(FRAMES.values(), nouns, SUFFIXES)
    ]


def text_vectors(build: "Build") -> np.ndarray:
    """Every galaxy's text vector in every AION modality, ``float16``, galaxies ×
    ``MODALITY_MODES`` × ``WEMM_DIM``."""
    network = stored_projector(build.text_projector)
    means = stored_means(build.whole_mode_index, build.tokens.count())
    found = np.empty((len(means), len(MODALITY_MODES), WEMM_DIM), np.float16)
    for start in range(0, len(means), GALAXIES):
        rows = slice(start, start + GALAXIES)
        found[rows] = (
            modality_vectors(network, torch.from_numpy(means[rows]).to(device()))
            .cpu()
            .numpy()
        )
    return found


def calibrated(vectors: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Each modality's vectors less their mean over galaxies, divided by the
    standard deviation of their scores over galaxies and ``directions``, in place."""
    spread = directions.T @ directions / len(directions)
    for modality in range(vectors.shape[1]):
        found = vectors[:, modality].astype(np.float32)
        found -= found.mean(axis=0)
        covariance = found.T @ found / len(found)
        vectors[:, modality] = found / np.sqrt((covariance * spread).sum())
    return vectors


def generate_text_index(build: "Build") -> None:
    """Build an inverted file index of every galaxy's text vector in every AION
    modality, each modality's vectors centered and scaled so their scores
    against generic queries spread alike.

    Spherical k-means on the GPU, when there is one, clusters the vectors'
    directions into ``4 * sqrt(vectors)`` clusters.
    """
    embedded = embed_queries(generic_queries())
    query_mean = embedded.mean(axis=0)
    vectors = calibrated(
        text_vectors(build), query_directions(embedded, query_mean)
    ).reshape(-1, WEMM_DIM)
    galaxies = len(vectors) // len(MODALITY_MODES)
    centroids = write_menus(
        build.text_index,
        TEXT_MENUS,
        vectors
        / np.sqrt(np.einsum("ij,ij->i", vectors, vectors, dtype=np.float32)).astype(
            np.float16
        )[:, None],
        {
            "galaxy": np.repeat(
                np.arange(galaxies, dtype=np.int32), len(MODALITY_MODES)
            ),
            "modality": np.tile(
                np.arange(len(MODALITY_MODES), dtype=np.int8), galaxies
            ),
            "vector": vectors,
        },
    )
    build.text_index.save_master_menu(
        {f"{TEXT_MENUS}_centroids": centroids, "query_mean": query_mean}
    )
