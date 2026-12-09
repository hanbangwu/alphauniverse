"""Measure whether slot-level search finds physically alike galaxies by the redshift
offset of its top matches, against that of random galaxies.
"""

import argparse
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import bootstrap

from alphauniverse.config import (
    HSC_TABLE_COLUMNS,
    LS_TABLE_COLUMNS,
)
from alphauniverse.data import data
from alphauniverse.encoding import store as encoding
from alphauniverse.search import pql, slot_level_search
from benchmarks.common import (
    TABLE_VALUES,
    commit,
    environment,
    log_run,
    memory,
    observed_spectrum_tokens,
    redshifts,
    spectrum_query,
    wavelength,
    with_spectrum,
)

SAMPLE = 1000
WINDOW = 16
TOP = 10


def selections(galaxy: int, rng: np.random.Generator) -> dict[str, pql.Query]:
    observed = observed_spectrum_tokens(wavelength(galaxy)).tolist()
    start = int(rng.integers(max(len(observed) - WINDOW, 0) + 1))
    kinds = {
        "spectrum_tokens_16": spectrum_query(
            galaxy, tuple(observed[start : start + WINDOW])
        ),
        "spectrum_tokens_all": spectrum_query(galaxy, tuple(observed)),
        "ls_table": pql.Query(
            galaxy=galaxy,
            table_values=tuple(
                (
                    pql.TABLE_SLOTS.index(("ls_table", 0))
                    + rng.choice(len(LS_TABLE_COLUMNS), TABLE_VALUES, replace=False)
                ).tolist()
            ),
        ),
    }
    if encoding.observed(data().tokens, "hsc")[galaxy]:
        chosen = pql.TABLE_SLOTS.index(("hsc_table", 0)) + rng.choice(
            len(HSC_TABLE_COLUMNS), TABLE_VALUES, replace=False
        )
        kinds["hsc_table"] = pql.Query(
            galaxy=galaxy, table_values=tuple(chosen.tolist())
        )
    return kinds


def offset(redshift: np.ndarray, chosen: np.ndarray, galaxy: int) -> float:
    return float(
        np.median(np.abs(redshift[chosen] - redshift[galaxy]) / (1 + redshift[galaxy]))
    )


def interval(values: list[float]) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"queries": 0}
    low, high = bootstrap(
        (finite,), np.mean, method="percentile", rng=0
    ).confidence_interval
    return {
        "queries": len(finite),
        "mean": round(float(finite.mean()), 4),
        "low": round(float(low), 4),
        "high": round(float(high), 4),
    }


def benchmark_slot_level_search_quality(sample: int) -> dict[str, Any]:
    redshift = redshifts()
    known = np.isfinite(redshift)
    rng = np.random.default_rng(0)
    null = np.random.default_rng(1)
    with_redshift = np.flatnonzero(known)
    galaxies = np.sort(
        rng.choice(np.flatnonzero(with_spectrum() & known), sample, replace=False)
    )
    measured: dict[str, list[float]] = defaultdict(list)
    for galaxy in galaxies.tolist():
        for kind, query in selections(galaxy, rng).items():
            found = slot_level_search.search(query).galaxies
            found = found[(found != galaxy) & known[found]]
            measured[kind].append(offset(redshift, found[:TOP], galaxy))
        chosen = null.choice(with_redshift[with_redshift != galaxy], TOP, replace=False)
        measured["random_galaxies"].append(offset(redshift, chosen, galaxy))

    return {
        "environment": environment(),
        "sample": sample,
        "window": WINDOW,
        "table_values": TABLE_VALUES,
        "top": TOP,
        "results": {
            kind: {"redshift": interval(values)} for kind, values in measured.items()
        },
        "memory": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=SAMPLE)
    log_run(
        "slot_level_search_quality",
        commit(),
        benchmark_slot_level_search_quality(parser.parse_args().sample),
    )
