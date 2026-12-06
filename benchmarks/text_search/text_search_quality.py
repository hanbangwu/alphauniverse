"""Measure whether text search ranks galaxies by the property a description names.

For opposite descriptions of a measured property (a red galaxy, a blue galaxy), ranks
every galaxy with the property measured and scores how well each description picks
out the third of galaxies it names, against its opposite description and random
query directions.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from alphauniverse.config import (
    DATASET_LS_SUFFIX,
    SEED,
    WEMM_DIM,
    device,
    galaxy_count,
)
from alphauniverse.dataset.dataset import dataset
from alphauniverse.text_search.text_search import (
    TextQuery,
    embed_queries,
    query_directions,
    text_vectors,
)
from benchmarks.common import environment, memory, redshifts, write_report

REPORT = Path("docs/benchmarks/text_search_quality.json")
TOP = TextQuery.model_fields["matches"].default
RANDOM_DIRECTIONS = 200
PAIRS = {
    "color": (
        (
            "a red galaxy",
            "a galaxy with red colors",
            "a reddish galaxy",
            "an orange-red galaxy",
            "a galaxy that looks red",
            "a galaxy with a red hue",
        ),
        (
            "a blue galaxy",
            "a galaxy with blue colors",
            "a bluish galaxy",
            "a blue-white galaxy",
            "a galaxy that looks blue",
            "a galaxy with a blue hue",
        ),
    ),
    "size": (
        (
            "a large galaxy",
            "a big galaxy",
            "an extended galaxy",
            "a galaxy with a large apparent size",
            "a galaxy that fills the frame",
            "a sprawling galaxy",
        ),
        (
            "a small galaxy",
            "a tiny galaxy",
            "a compact galaxy",
            "a galaxy with a small apparent size",
            "a galaxy that appears as a small dot",
            "a point-like galaxy",
        ),
    ),
    "brightness": (
        (
            "a faint galaxy",
            "a very faint galaxy",
            "a dim galaxy",
            "a galaxy that appears faint",
            "a barely visible galaxy",
            "a faint, dim smudge",
        ),
        (
            "a bright galaxy",
            "a very bright galaxy",
            "a brilliant galaxy",
            "a galaxy that appears bright",
            "a galaxy that shines brightly",
            "a bright, prominent galaxy",
        ),
    ),
    "shape": (
        (
            "a round galaxy",
            "a face-on galaxy",
            "a circular galaxy",
            "a galaxy seen face-on",
            "a galaxy with a round shape",
            "a galaxy that looks circular",
        ),
        (
            "an edge-on galaxy",
            "an edge-on disk galaxy",
            "a thin, elongated galaxy",
            "a galaxy seen edge-on",
            "a cigar-shaped galaxy",
            "a needle-like galaxy",
        ),
    ),
    "redshift": (
        (
            "a distant galaxy",
            "a galaxy at high redshift",
            "a faraway galaxy",
            "a high-redshift galaxy",
            "a very distant galaxy",
            "a remote galaxy",
        ),
        (
            "a nearby galaxy",
            "a galaxy at low redshift",
            "a local galaxy",
            "a low-redshift galaxy",
            "a very nearby galaxy",
            "a galaxy close to us",
        ),
    ),
}
SIDES = ("high", "low")


def ls_values(name: str) -> np.ndarray:
    column = dataset().data.column(f"{name}{DATASET_LS_SUFFIX}")
    return column.fill_null(np.nan).to_numpy().astype(np.float64)


def properties() -> dict[str, np.ndarray]:
    flux_g, flux_r = ls_values("FLUX_G"), ls_values("FLUX_R")
    ellipticity = np.hypot(ls_values("SHAPE_E1"), ls_values("SHAPE_E2"))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "color": -2.5 * np.log10(flux_g / flux_r),
            "size": ls_values("SHAPE_R"),
            "brightness": 22.5 - 2.5 * np.log10(flux_r),
            "shape": (1 - ellipticity) / (1 + ellipticity),
            "redshift": redshifts(),
        }


def thirds(values: np.ndarray) -> dict[str, np.ndarray]:
    low, high = np.quantile(values, [1 / 3, 2 / 3])
    return {"high": values > high, "low": values < low}


def phrasing(
    target: np.ndarray, own: np.ndarray, opposite: np.ndarray
) -> dict[str, float]:
    page = np.argsort(-own)[:TOP]
    return {
        "average_precision": round(float(average_precision_score(target, own)), 4),
        "opposite_average_precision": round(
            float(average_precision_score(target, opposite)), 4
        ),
        f"precision@{TOP}": round(float(target[page].mean()), 4),
    }


def pair(
    phrasings: tuple[tuple[str, ...], tuple[str, ...]],
    values: np.ndarray,
    scores: dict[str, np.ndarray],
    random_scores: np.ndarray,
) -> dict[str, Any]:
    known = np.isfinite(values)
    targets = thirds(values[known])
    sides = {}
    for side, own, opposite in zip(SIDES, phrasings, phrasings[::-1], strict=True):
        target = targets[side]
        nulls = [average_precision_score(target, row[known]) for row in random_scores]
        sides[side] = {
            "base_rate": round(float(target.mean()), 4),
            "random_null": round(float(np.quantile(nulls, 0.95)), 4),
            "phrasings": {
                text: phrasing(target, scores[text][known], scores[contrary][known])
                for text, contrary in zip(own, opposite, strict=True)
            },
        }
    return {"galaxies": int(known.sum()), "sides": sides}


def benchmark_text_search_quality() -> dict[str, Any]:
    stored = text_vectors()
    texts = [text for both in PAIRS.values() for side in both for text in side]
    directions = query_directions(embed_queries(texts), stored.query_mean)
    scores = dict(zip(texts, (directions @ stored.vectors.T).numpy(), strict=True))
    random_directions = F.normalize(
        torch.from_numpy(
            np.random.default_rng(SEED).standard_normal((RANDOM_DIRECTIONS, WEMM_DIM))
        ).float(),
        dim=1,
    )
    random_scores = (random_directions @ stored.vectors.T).numpy()
    values = properties()
    return {
        "environment": environment(),
        "device": str(device()),
        "galaxies": galaxy_count(),
        "top": TOP,
        "random_directions": RANDOM_DIRECTIONS,
        "pairs": {
            name: pair(phrasings, values[name], scores, random_scores)
            for name, phrasings in PAIRS.items()
        },
        "memory": memory(),
    }


if __name__ == "__main__":
    write_report(REPORT, benchmark_text_search_quality())
