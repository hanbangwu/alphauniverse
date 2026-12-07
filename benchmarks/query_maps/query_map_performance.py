"""Time query maps: building a galaxy's agreement matrix, the All query map from a
built one, and an any-position All query map from a new sample.

asv reruns ``setup`` before every sample, so the queries rotate in an iterator cached
per process, which carries on across reruns, after one call to load what a call reads.
A rotation of more galaxies than ``pql.AGREEMENT_GALAXIES`` misses the cache on every
call; one of fewer, all built first, hits it.
"""

from collections.abc import Iterator
from functools import cache
from itertools import cycle

from alphauniverse.search import pql
from benchmarks.common import IMAGE_TOKENS, queries

QUERIES = 30
REPEATED = 4
MATCHES = 32


@cache
def new_galaxies() -> Iterator[int]:
    batch = queries(QUERIES + 1, IMAGE_TOKENS, MATCHES)
    pql.agreements(batch[0].galaxy)
    return cycle(query.galaxy for query in batch[1:])


@cache
def built_queries() -> Iterator[pql.Query]:
    batch = queries(REPEATED, IMAGE_TOKENS, MATCHES)
    for query in batch:
        pql.saliency(query)
    return cycle(batch)


@cache
def new_anywhere_queries() -> Iterator[pql.Query]:
    batch = [
        query.model_copy(update={"anywhere": ("ls_image",)})
        for query in queries(QUERIES + 1, IMAGE_TOKENS, MATCHES)
    ]
    pql.saliency(batch[0])
    return cycle(batch[1:])


class Agreements:
    def setup(self) -> None:
        self.galaxies = new_galaxies()

    def time_agreements(self) -> None:
        pql.agreements(next(self.galaxies))


class Saliency:
    def setup(self) -> None:
        self.queries = built_queries()

    def time_saliency(self) -> None:
        pql.saliency(next(self.queries))


class AnywhereSaliency:
    def setup(self) -> None:
        self.queries = new_anywhere_queries()

    def time_saliency(self) -> None:
        pql.saliency(next(self.queries))
