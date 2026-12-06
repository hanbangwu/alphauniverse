"""Time whole-mode search over all seven modes: the scores, the ranking, the maps,
the missing-data marks and the whole search.
"""

import argparse
import time
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch.nn.functional as F

from alphauniverse.config import AION_MODALITIES, MODES, galaxy_count
from alphauniverse.predictions.store import row
from alphauniverse.search import mode_search, pql, slot_search
from alphauniverse.search.store import WHOLE_MODE_INDEX_STORE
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
STAGES = ["scores", "ranking", "maps", "predicted"]


def stage_times(query: pql.ModeQuery) -> dict[str, float]:
    marks = [time.perf_counter()]
    scored = np.full(galaxy_count(), -np.inf, np.float32)
    for mode in query.modes:
        means = mode_search.mode_means(
            slot_search.slot_embeddings(
                row(query.galaxy), mode, slot_search.tables(mode)
            ),
            mode,
        )
        for modality, direction in zip(
            AION_MODALITIES[mode], F.normalize(means[0], dim=-1), strict=True
        ):
            galaxies, found = slot_search.matched(
                WHOLE_MODE_INDEX_STORE, modality, direction[None]
            )
            np.maximum.at(scored, galaxies, found)
    marks.append(time.perf_counter())
    galaxies = pql.ranked(scored, query.galaxy, query.matches, ())
    marks.append(time.perf_counter())
    forms = pql.galaxy_forms(query.galaxy)
    pql.maps(forms, pql.slot_peaks(forms), pql.PREDICTIONS_STORE.take(galaxies))
    marks.append(time.perf_counter())
    pql.predicted(query.modes, galaxies)
    marks.append(time.perf_counter())
    return {
        name: (stop - start) * 1000
        for name, (start, stop) in zip(STAGES, pairwise(marks), strict=True)
    }


def benchmark_mode_search_performance(runs: int) -> dict[str, Any]:
    timed = {
        "load": summary(
            [elapsed(lambda: slot_search.master_menu(WHOLE_MODE_INDEX_STORE))]
        )
    }
    batch = [
        pql.ModeQuery(galaxy=query.galaxy, modes=MODES, matches=MATCHES)
        for query in queries(runs + 1, IMAGE_TOKENS, MATCHES)
    ]
    mode_search.search(batch[0])
    samples = [stage_times(query) for query in batch[1:]]
    for name in STAGES:
        timed[name] = summary([sample[name] for sample in samples])
    timed["search"] = summary(
        [elapsed(partial(mode_search.search, query)) for query in batch[1:]]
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
