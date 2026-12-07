"""Time slot-level search: loading the slot master menu, and searches with 4
image cells at 32, 64 and 128 matches.

asv reruns ``setup`` before every sample, so the queries rotate in an iterator cached
per process, which carries on across reruns, after one search to load what a search
reads.
"""

from collections.abc import Iterator
from functools import cache
from itertools import cycle

from alphauniverse.search import pql, slot_level_search
from benchmarks.common import IMAGE_TOKENS, queries

QUERIES = 30


def timeraw_load() -> tuple[str, str]:
    return (
        "slot_level_search.master_menu(SLOT_INDEX_STORE)",
        (
            "from alphauniverse.search import slot_level_search\n"
            "from alphauniverse.search.store import SLOT_INDEX_STORE"
        ),
    )


@cache
def rotation(matches: int) -> Iterator[pql.Query]:
    batch = queries(QUERIES + 1, IMAGE_TOKENS, matches)
    slot_level_search.search(batch[0])
    return cycle(batch[1:])


class SlotLevelSearch:
    params = (32, 64, 128)
    param_names = ("matches",)

    def setup(self, matches: int) -> None:
        self.queries = rotation(matches)

    def time_search(self, matches: int) -> None:
        slot_level_search.search(next(self.queries))
