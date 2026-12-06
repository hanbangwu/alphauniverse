"""Time text search: loading WeMM-Embedding and the text vectors once, then
embedding a query, ranking every galaxy by it, and a whole ``search_by_text`` call.
"""

import argparse
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from alphauniverse import search_by_text
from alphauniverse.config import SEED, device
from alphauniverse.text_search.build.text_regression import generic_queries
from alphauniverse.text_search.text_search import (
    TextQuery,
    embed_queries,
    embed_query,
    text_model,
    text_search,
    text_vectors,
)
from benchmarks.common import elapsed, environment, memory, summary, write_report

REPORT = Path("docs/benchmarks/text_search_performance.json")
RUNS = 30


def benchmark_text_search_performance(runs: int) -> dict[str, Any]:
    loads = {
        "text_model_ms": round(elapsed(text_model), 3),
        "text_vectors_ms": round(elapsed(text_vectors), 3),
    }
    texts = (
        np.random.default_rng(SEED)
        .choice(generic_queries(), runs + 1, replace=False)
        .tolist()
    )
    embedded = dict(zip(texts, embed_queries(texts), strict=True))
    timings = {
        "embed": [elapsed(partial(embed_query, text)) for text in texts],
        "rank": [
            elapsed(partial(text_search, TextQuery(text=text), embedded.__getitem__))
            for text in texts
        ],
        "search_by_text": [elapsed(partial(search_by_text, text)) for text in texts],
    }
    return {
        "environment": environment(),
        "device": str(device()),
        "runs": runs,
        "load": loads,
        **{name: summary(samples[1:]) for name, samples in timings.items()},
        "memory": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=RUNS)
    write_report(REPORT, benchmark_text_search_performance(parser.parse_args().runs))
