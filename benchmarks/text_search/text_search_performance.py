"""Time text search as the website runs it: loading WeMM-Embedding and embedding a
query on the embedding GPU, and loading the text vectors and ranking every galaxy by
an embedded query on the serving CPU.

Ranking costs the same for any query direction, so it ranks random directions and
needs no model. asv reruns ``setup`` before every sample, so the queries rotate in an
iterator cached per process, which carries on across reruns, after one call to load
what a call reads.
"""

from collections.abc import Iterator
from functools import cache
from itertools import cycle

import numpy as np

from alphauniverse.config import SEED, WEMM_DIM
from alphauniverse.data import data
from alphauniverse.text_search.build.text_regression import generic_queries
from alphauniverse.text_search.text_search import TextQuery, embed_query, text_search

QUERIES = 30
LOAD = (
    "from alphauniverse.data import data\n"
    "from alphauniverse.text_search.text_search import text_model, text_vectors"
)


def timeraw_text_model() -> tuple[str, str]:
    return "text_model()", LOAD


def timeraw_text_vectors() -> tuple[str, str]:
    return "text_vectors(data().text_vectors)", LOAD


@cache
def texts() -> Iterator[str]:
    chosen = (
        np.random.default_rng(SEED)
        .choice(generic_queries(), QUERIES + 1, replace=False)
        .tolist()
    )
    embed_query(chosen[0])
    return cycle(chosen[1:])


@cache
def directions() -> Iterator[np.ndarray]:
    chosen = (
        np.random.default_rng(SEED)
        .standard_normal((QUERIES + 1, WEMM_DIM))
        .astype(np.float32)
    )
    text_search(TextQuery(text="a galaxy"), lambda _: chosen[0], data().text_vectors)
    return cycle(chosen[1:])


class TextEmbedding:
    def setup(self) -> None:
        self.texts = texts()

    def time_embed(self) -> None:
        embed_query(next(self.texts))


class TextRanking:
    def setup(self) -> None:
        self.directions = directions()

    def time_rank(self) -> None:
        direction = next(self.directions)
        text_search(
            TextQuery(text="a galaxy"), lambda _: direction, data().text_vectors
        )
