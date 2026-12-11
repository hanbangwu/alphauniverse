from __future__ import annotations

from collections.abc import Callable
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Annotated, NamedTuple

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer

from alphauniverse.config import (
    MODALITY_MODES,
    MODES,
    PROBED_CLUSTERS,
    QUERY_PREFIX,
    TEXT_MENUS,
    WEMM,
    WEMM_DIM,
    device,
    tensor,
)
from alphauniverse.search.store import VectorIndex

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

LOADING = Lock()
MODALITY_MODE_POSITIONS = np.array(
    [MODES.index(mode) for mode, _ in MODALITY_MODES.values()]
)


class TextQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: Annotated[str, Field(min_length=1, max_length=500)]
    matches: Annotated[int, Field(ge=1, le=128)] = 32


class TextResults(NamedTuple):
    galaxies: np.ndarray
    scores: np.ndarray
    modes: np.ndarray


@cache
def text_model() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    kernels = (
        {
            "dtype": torch.bfloat16,
            "use_kernels": True,
            "attn_implementation": "kernels-community/flash-attn2",
        }
        if device().type == "cuda"
        else {}
    )
    model = SentenceTransformer(
        WEMM,
        device=device(),
        trust_remote_code=True,
        truncate_dim=WEMM_DIM,
        model_kwargs=kernels,
    )
    trained = Tokenizer.from_file(hf_hub_download(WEMM, "tokenizer.json"))
    model[0].processor.tokenizer.backend_tokenizer.normalizer = trained.normalizer
    return model


def augmented(text: str) -> str:
    return QUERY_PREFIX.format(text)


def embed_query(text: str) -> np.ndarray:
    return embed_queries([text])[0]


def embed_queries(texts: list[str]) -> np.ndarray:
    with LOADING:
        model = text_model()
    return model.encode_query(list(map(augmented, texts)), normalize_embeddings=True)


@cache
def text_menu(store: VectorIndex) -> tuple[np.ndarray, np.ndarray]:
    """The text index's centroids and the generic queries' mean embedding."""
    menu = store.master_menu()
    return menu[f"{TEXT_MENUS}_centroids"].astype(np.float32), menu["query_mean"]


def query_directions(embedded: np.ndarray, mean: np.ndarray) -> np.ndarray:
    centered = embedded - mean
    return centered / np.linalg.norm(centered, axis=-1, keepdims=True)


def scored(
    directions: np.ndarray, store: VectorIndex, clusters: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The galaxies with a text vector in ``clusters``, in galaxy order, and each
    one's best score in each mode against each of ``directions``: galaxies ×
    ``MODES`` × directions, ``-inf`` where it has none in the mode."""
    menus = store.menus(TEXT_MENUS, clusters)
    scores = tensor(menus.column("vector")).astype(np.float32) @ directions.T
    galaxies, owners = np.unique(menus.column("galaxy").to_numpy(), return_inverse=True)
    modes = np.full((len(galaxies), len(MODES), len(directions)), -np.inf, np.float32)
    positions = MODALITY_MODE_POSITIONS[menus.column("modality").to_numpy()]
    np.maximum.at(modes, (owners, positions), scores)
    return galaxies, modes


def text_search(
    query: TextQuery, embed: Callable[[str], np.ndarray], store: VectorIndex
) -> TextResults:
    """Galaxies by their best score in any AION modality in the clusters searched,
    with their best score in each mode, ``-inf`` where none was found."""
    with LOADING:
        centroids, mean = text_menu(store)
    direction = query_directions(embed(query.text), mean)
    probed = np.argsort(-(centroids @ direction))[:PROBED_CLUSTERS]
    galaxies, modes = scored(direction[None], store, probed.tolist())
    modes = modes[..., 0]
    best = modes.max(axis=1)
    top = np.argsort(-best, kind="stable")[: query.matches]
    return TextResults(galaxies[top], best[top], modes[top])
