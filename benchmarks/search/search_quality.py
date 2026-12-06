"""Measure whether similarity search finds physically alike galaxies: the redshift
offset of the top matches, whether a galaxy with its spectrum hidden finds itself,
and how much having a spectrum lifts a match.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch.nn.functional as F
from scipy.stats import bootstrap

from alphauniverse.config import (
    HSC_TABLE_COLUMNS,
    LS_TABLE_COLUMNS,
    REDSHIFT,
    SPECTRUM_MODES,
    TOKEN_SURVEYS,
)
from alphauniverse.encoding import store as encoding
from alphauniverse.encoding.store import TOKENS_STORE
from alphauniverse.predictions import store as predictions
from alphauniverse.search import pql, slot_search
from benchmarks.common import (
    TABLE_VALUES,
    environment,
    memory,
    observed_spectrum_tokens,
    redshifts,
    spectrum_query,
    wavelength,
    with_spectrum,
    write_report,
)

REPORT = Path("docs/benchmarks/search_quality.json")
SAMPLE = 1000
WINDOW = 16
TOP = 10
POOL = 32
FLIPS = 20
NEAR = 0.01


def all_scores(query: pql.Query) -> np.ndarray:
    return np.max(
        [
            slot_search.mode_scores(query.galaxy, mode, slots)
            for mode, slots in pql.selection(query).items()
        ],
        axis=0,
    )


def exact_scores(rows: predictions.PredictionRows, query: pql.Query) -> np.ndarray:
    ((mode, slots),) = pql.selection(query).items()
    tables = slot_search.tables(mode)
    queries = slot_search.slot_embeddings(predictions.row(query.galaxy), mode, tables)
    vectors = slot_search.slot_embeddings(rows, mode, tables)
    similarities = (
        F.normalize(vectors, dim=-1) @ F.normalize(queries[0, slots], dim=-1).T
    )
    return similarities.amax(dim=(1, 2)).numpy(force=True)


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
    if encoding.observed("hsc")[galaxy]:
        chosen = pql.TABLE_SLOTS.index(("hsc_table", 0)) + rng.choice(
            len(HSC_TABLE_COLUMNS), TABLE_VALUES, replace=False
        )
        kinds["hsc_table"] = pql.Query(
            galaxy=galaxy, table_values=tuple(chosen.tolist())
        )
    return kinds


def hidden(galaxies: np.ndarray) -> predictions.PredictionRows:
    from alphauniverse.encoding.build import encode
    from alphauniverse.predictions.build import predictions as predictions_module

    table = pa.table(
        {"galaxy": TOKENS_STORE.object_ids()}
        | {survey: TOKENS_STORE.cells(survey) for survey in TOKEN_SURVEYS}
    )
    records = []
    for row in table.take(galaxies).to_pylist():
        row |= dict.fromkeys((*SPECTRUM_MODES.values(), REDSHIFT))
        encoded, mask, _ = encode.context(predictions_module.inputs(row))
        predicted = predictions_module.decode(encoded, mask, predictions_module.TARGETS)
        records.append(
            predictions_module.record(
                row["galaxy"],
                predicted,
                {
                    survey: predictions.PREDICTIONS_STORE.basis(survey)
                    for survey in SPECTRUM_MODES.values()
                },
            )
        )
    return predictions.ArrowRows(predictions.prediction_batch(records))


def bias(
    seen: np.ndarray, unseen: np.ndarray, near: np.ndarray, flips: np.ndarray
) -> tuple[float, float]:
    availability, evidence = [], []
    for flip in flips:
        top = np.argsort(-np.where(flip, seen, unseen), kind="stable")[:POOL]
        for pool, shares in ((~near, availability), (near, evidence)):
            picked = top[pool[top]]
            if len(picked) and pool.any():
                shares.append(flip[picked].mean() - flip[pool].mean())
    return (
        float(np.mean(availability)) if availability else np.nan,
        float(np.mean(evidence)) if evidence else np.nan,
    )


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


def benchmark_search_quality(sample: int) -> dict[str, Any]:
    redshift = redshifts()
    known = np.isfinite(redshift)
    rng = np.random.default_rng(0)
    galaxies = np.sort(
        rng.choice(np.flatnonzero(with_spectrum() & known), sample, replace=False)
    )
    hidden_rows = hidden(galaxies)
    flips = rng.random((FLIPS, sample)) < 0.5

    measured: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for position, galaxy in enumerate(galaxies.tolist()):
        others = np.arange(sample) != position
        near = (
            np.abs(redshift[galaxies] - redshift[galaxy]) / (1 + redshift[galaxy])
            < NEAR
        )
        for kind, query in selections(galaxy, rng).items():
            values = measured[kind]
            scores = all_scores(query)
            order = np.argsort(-scores, kind="stable")
            order = order[(order != galaxy) & known[order]]
            values["redshift"].append(offset(redshift, order[:TOP], galaxy))
            if not (query.desi_spectrum or query.sdss_spectrum):
                continue

            unseen = exact_scores(hidden_rows, query)
            values["identity"].append(
                float((np.delete(scores, galaxy) > unseen[position]).sum() < TOP)
            )
            availability, evidence = bias(
                scores[galaxies][others],
                unseen[others],
                near[others],
                flips[:, others],
            )
            values["availability"].append(availability)
            values["evidence"].append(evidence)

    return {
        "environment": environment(),
        "sample": sample,
        "window": WINDOW,
        "table_values": TABLE_VALUES,
        "top": TOP,
        "pool": POOL,
        "flips": FLIPS,
        "near": NEAR,
        "results": {
            kind: {metric: interval(values) for metric, values in metrics.items()}
            for kind, metrics in measured.items()
        },
        "memory": memory(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=SAMPLE)
    write_report(REPORT, benchmark_search_quality(parser.parse_args().sample))
