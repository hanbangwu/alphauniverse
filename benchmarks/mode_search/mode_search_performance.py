"""Time whole-mode search: loading the token search vectors, then, over all seven modes
at the same place and at any position, the ranking, the maps, the missing-data marks
and the whole search.
"""

import argparse
import time
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, get_args

from alphauniverse.config import GRAM_NAMES, MODES, TokenMode
from alphauniverse.predictions import whole_mode
from alphauniverse.search import pql
from benchmarks.common import (
    IMAGE_TOKENS,
    elapsed,
    environment,
    memory,
    queries,
    summary,
    write_report,
)

REPORT = Path("docs/benchmarks/mode_search_performance.json")
RUNS = 30
MATCHES = 32
STAGES = ["ranking", "maps", "predicted"]
LAYOUTS = {"same_place": frozenset(), "any_position": frozenset(get_args(TokenMode))}


def stage_times(query: pql.ModeQuery) -> dict[str, float]:
    marks = [time.perf_counter()]
    totals = {}
    for mode in MODES:
        found = whole_mode.stored(
            f"{mode}_anywhere" if mode in query.anywhere else mode
        )
        matched = whole_mode.scores(found["queries"][[query.galaxy]], found)
        totals[mode] = matched[0].double().numpy()
    scored = sum(whole_mode.contributions(totals).values())
    galaxies = pql.ranked(scored, query.galaxy, query.matches, ())
    marks.append(time.perf_counter())
    forms = pql.galaxy_forms(query.galaxy)
    pql.maps(forms, pql.slot_peaks(forms), pql.PREDICTIONS_STORE.take(galaxies))
    marks.append(time.perf_counter())
    pql.predicted(totals, galaxies)
    marks.append(time.perf_counter())
    return {
        name: (stop - start) * 1000
        for name, (start, stop) in zip(STAGES, pairwise(marks), strict=True)
    }


def benchmark_mode_search_performance(runs: int) -> dict[str, Any]:
    timed = {
        "load": summary(
            [elapsed(lambda: [whole_mode.stored(name) for name in GRAM_NAMES])]
        )
    }
    galaxies = [query.galaxy for query in queries(runs + 1, IMAGE_TOKENS, MATCHES)]
    for layout, anywhere in LAYOUTS.items():
        batch = [
            pql.ModeQuery(
                galaxy=galaxy, modes=MODES, anywhere=anywhere, matches=MATCHES
            )
            for galaxy in galaxies
        ]
        pql.mode_search(batch[0])
        samples = [stage_times(query) for query in batch[1:]]
        for name in STAGES:
            timed[f"{layout}_{name}"] = summary([sample[name] for sample in samples])
        timed[f"{layout}_search"] = summary(
            [elapsed(partial(pql.mode_search, query)) for query in batch[1:]]
        )
    return {
        "environment": environment(),
        "runs": runs,
        "timings": timed,
        "memory": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=RUNS)
    write_report(REPORT, benchmark_mode_search_performance(parser.parse_args().runs))
