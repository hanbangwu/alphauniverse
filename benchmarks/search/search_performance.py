"""Time similarity search from a selection: each stage of a search, whole searches
and an any-position search, for the checked-out commit and the stored report's
fastest version.
"""

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from alphauniverse import config
from alphauniverse.search import pql
from benchmarks.common import (
    IMAGE_TOKENS,
    elapsed,
    environment,
    git,
    memory,
    queries,
    summary,
    write_report,
)

STAGES = [
    "selection",
    "forms",
    "sums",
    "combine",
    "similarity",
    "order",
    "maps",
    "predicted",
]
MATCHES = (32, 64, 128)
RUNS = 30
SOURCES = ["src", "benchmarks"]
REPORT = Path("docs/benchmarks/search_performance.json")
ENTRY = (
    "import json, sys\n"
    "from alphauniverse.config import DATASET_REVISION\n"
    "from benchmarks.search.search_performance import stages\n"
    "print(json.dumps(stages(int(sys.argv[1])) | {'revision': DATASET_REVISION}))"
)


def stage_times(query: pql.Query) -> dict[str, float]:
    marks = [time.perf_counter()]
    selected = pql.selection(query)
    marks.append(time.perf_counter())
    forms = pql.galaxy_forms(query.galaxy)
    peaks = pql.slot_peaks(forms)
    marks.append(time.perf_counter())
    totals = pql.mode_totals(query.galaxy, selected, {})
    marks.append(time.perf_counter())
    scored = pql.combine(totals)
    marks.append(time.perf_counter())
    pql.similarity(pql.fractions(pql.selected_peaks(peaks, selected), totals))
    marks.append(time.perf_counter())
    galaxies = pql.ranked(scored, query.galaxy, query.matches, ())
    marks.append(time.perf_counter())
    pql.maps(forms, peaks, pql.PREDICTIONS_STORE.take(galaxies))
    marks.append(time.perf_counter())
    pql.predicted(selected, galaxies)
    marks.append(time.perf_counter())
    return {
        name: (stop - start) * 1000
        for name, (start, stop) in zip(STAGES, pairwise(marks), strict=True)
    }


def whole_searches(runs: int, matches: int) -> dict[str, Any]:
    batch = queries(runs + 1, IMAGE_TOKENS, matches)
    pql.search(batch[0])
    return summary([elapsed(partial(pql.search, query)) for query in batch[1:]])


def anywhere_times(runs: int) -> dict[str, Any]:
    searches = [
        elapsed(
            partial(pql.search, query.model_copy(update={"anywhere": ("ls_image",)}))
        )
        for query in queries(runs + 1, IMAGE_TOKENS, MATCHES[0])
    ]
    return {"search": summary(searches[1:])}


def stages(runs: int, matches: int = MATCHES[0]) -> dict[str, Any]:
    batch = queries(runs + 1, IMAGE_TOKENS, matches)
    stage_times(batch[0])
    samples = [stage_times(query) for query in batch[1:]]
    medians = {
        name: float(np.median([sample[name] for sample in samples])) for name in STAGES
    }
    total = sum(medians.values())
    return {
        "environment": environment(),
        "runs": runs,
        "matches": matches,
        "total_p50_ms": round(total, 3),
        "stages": {
            name: {
                "p50_ms": round(median, 3),
                "share": round(median / total, 4),
            }
            for name, median in medians.items()
        },
        "searches": {
            f"matches={asked}": whole_searches(runs, asked) for asked in MATCHES
        },
        "anywhere": anywhere_times(runs),
        "memory": memory(),
    }


def benchmark_search_performance(
    sources: dict[str, bytes], order: list[str], runs: int
) -> dict[str, Any]:
    report = {"environment": environment(), "order": order}
    root = Path(tempfile.mkdtemp())
    for name, source_archive in sources.items():
        with tarfile.open(fileobj=io.BytesIO(source_archive)) as bundle:
            bundle.extractall(root / name, filter="data")

    rounds: dict[str, list[dict[str, Any]]] = {name: [] for name in sources}
    for position, name in enumerate(order):
        try:
            completed = subprocess.run(
                [sys.executable, "-c", ENTRY, str(runs)],
                cwd=root / name,
                env=os.environ
                | {
                    "PYTHONPATH": "src",
                    "ALPHAUNIVERSE_DATA_DIR": str(config.BUILD_DIR.resolve()),
                },
                capture_output=True,
                text=True,
                check=True,
                timeout=60 * 60,
            )
            result = json.loads(completed.stdout.splitlines()[-1])
        except subprocess.CalledProcessError as failure:
            result = {"error": f"exit {failure.returncode}: {failure.stderr[-2000:]}"}
        except subprocess.TimeoutExpired:
            result = {"error": "no result within an hour"}
        except (ValueError, IndexError):
            result = {"error": f"no report on stdout: {completed.stdout[-2000:]}"}
        rounds[name].append(result | {"position": position})
    return report | {"rounds": rounds, "memory": memory()}


def present(commit: str) -> list[str]:
    return git("ls-tree", "--name-only", commit, *SOURCES).split()


def code(commit: str) -> str:
    return git("rev-parse", *(f"{commit}:{source}" for source in present(commit)))


def main(
    runs: int,
    measure: Callable[
        [dict[str, bytes], list[str], int], dict[str, Any]
    ] = benchmark_search_performance,
) -> None:
    commits = {"current": git("rev-parse", "HEAD")}
    current_code = code("HEAD")
    notes = []
    stored = json.loads(REPORT.read_text()).get("best") if REPORT.exists() else None
    if stored:
        try:
            stored_code = code(stored["commit"])
        except subprocess.CalledProcessError:
            notes.append(f"best {stored['commit']} is not in this clone")
            stored = None
        else:
            if stored_code != current_code:
                commits["best"] = stored["commit"]
    names = list(commits)
    sources = {
        name: subprocess.check_output(["git", "archive", commit, *present(commit)])
        for name, commit in commits.items()
    }
    timed = measure(sources, names + names[::-1] if len(names) > 1 else names, runs)
    report = {
        "commits": commits,
        "notes": notes,
        "stages": timed | {"locked_dependencies": "current"},
    }
    means = {
        name: float(np.mean([entry["total_p50_ms"] for entry in rounds]))
        for name, rounds in report["stages"]["rounds"].items()
        if all("error" not in entry for entry in rounds)
    }
    if means:
        best = min(means, key=means.__getitem__)
        report["best"] = {
            "name": best,
            "commit": commits[best],
            "total_p50_ms": round(means[best], 3),
        }
    elif stored:
        report["best"] = {"commit": stored["commit"]}
        notes.append("no version timed fully, so best keeps the stored commit")
    write_report(REPORT, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=RUNS)
    main(parser.parse_args().runs)
