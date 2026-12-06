"""Time query maps: building a galaxy's agreement matrix and the All query map from
it, and an any-position All query map, first and repeated.
"""

import argparse
from functools import partial
from pathlib import Path
from typing import Any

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

REPORT = Path("docs/benchmarks/query_map_performance.json")
RUNS = 30
SAMPLES = 4
MATCHES = 32


def matrix_times() -> dict[str, Any]:
    batch = queries(SAMPLES + 1, IMAGE_TOKENS, MATCHES)
    pql.saliency(batch[0])
    pql.agreements.cache_clear()
    builds = [elapsed(partial(pql.agreements, query.galaxy)) for query in batch[1:]]
    maps = [elapsed(partial(pql.saliency, query)) for query in batch[1:]]
    return {"agreements": summary(builds), "saliency": summary(maps)}


def anywhere_times(runs: int) -> dict[str, Any]:
    firsts, repeats = [], []
    for query in queries(runs + 1, IMAGE_TOKENS, MATCHES):
        anywhere = query.model_copy(update={"anywhere": ("ls_image",)})
        firsts.append(elapsed(partial(pql.saliency, anywhere)))
        repeats.append(elapsed(partial(pql.saliency, anywhere)))
    return {"saliency": summary(firsts[1:]), "repeat_saliency": summary(repeats[1:])}


def benchmark_query_map_performance(runs: int) -> dict[str, Any]:
    return {
        "environment": environment(),
        "runs": runs,
        "samples": SAMPLES,
        "matrices": matrix_times(),
        "anywhere": anywhere_times(runs),
        "memory": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=RUNS)
    write_report(REPORT, benchmark_query_map_performance(parser.parse_args().runs))
