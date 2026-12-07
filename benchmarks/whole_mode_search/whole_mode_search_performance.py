"""Time whole-mode search over all seven modes: loading the whole-mode master menu,
and searches.

asv reruns ``setup`` before every sample, so the queries rotate in an iterator cached
per process, which carries on across reruns, after one search to load what a search
reads.
"""

from collections.abc import Iterator
from functools import cache
from itertools import cycle

from alphauniverse.config import MODES
from alphauniverse.search import pql, whole_mode_search
from benchmarks.common import IMAGE_TOKENS, queries

QUERIES = 30
MATCHES = 32


def timeraw_load() -> tuple[str, str]:
    return (
        "slot_level_search.master_menu(WHOLE_MODE_INDEX_STORE)",
        (
            "from alphauniverse.search import slot_level_search\n"
            "from alphauniverse.search.store import WHOLE_MODE_INDEX_STORE"
        ),
    )


@cache
def rotation() -> Iterator[pql.ModeQuery]:
    batch = [
        pql.ModeQuery(galaxy=query.galaxy, modes=MODES, matches=MATCHES)
        for query in queries(QUERIES + 1, IMAGE_TOKENS, MATCHES)
    ]
    whole_mode_search.search(batch[0])
    return cycle(batch[1:])


class WholeModeSearch:
    def setup(self) -> None:
        self.queries = rotation()

    def time_search(self) -> None:
        whole_mode_search.search(next(self.queries))
