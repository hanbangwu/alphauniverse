"""Helpers shared by the benchmarks: timing, query sampling, dataset values and the
run's environment and memory.
"""

import json
import os
import resource
import subprocess
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from aion.modalities import DESISpectrum, LegacySurveyImage
from threadpoolctl import threadpool_info

from alphauniverse.config import (
    AION_SPECTRUM_ORIGIN,
    AION_SPECTRUM_PIXEL,
    DATASET_DESI_SUFFIX,
    DATASET_REVISION,
    DATASET_SDSS_SUFFIX,
    SPECTRUM_MODES,
    TOKEN_GRAMS,
    TOKEN_SURVEYS,
    SpectrumSurvey,
    galaxy_count,
)
from alphauniverse.dataset.dataset import dataset, samples
from alphauniverse.encoding import store as encoding
from alphauniverse.predictions.store import AION_PREDICTIONS_STORE
from alphauniverse.search import pql

AION_SPECTRUM_TOKEN_WIDTH = 32 * AION_SPECTRUM_PIXEL
IMAGE_TOKENS = 4
SPECTRUM_TOKENS = 4
TABLE_VALUES = 4
COMBINED = {
    "same_place": tuple(TOKEN_GRAMS),
    "any_position": tuple(names[-1] for names in TOKEN_GRAMS.values()),
}


def elapsed(call: Callable[[], Any]) -> float:
    start = time.perf_counter()
    call()
    return (time.perf_counter() - start) * 1000


def summary(samples: list[float]) -> dict[str, Any]:
    return {
        "runs": len(samples),
        "p50_ms": round(float(np.percentile(samples, 50)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
    }


def queries(count: int, image_token_count: int, matches: int) -> list[pql.Query]:
    rng = np.random.default_rng(0)
    return [
        pql.Query(
            galaxy=int(rng.integers(galaxy_count())),
            ls_image=tuple(
                int(image_token)
                for image_token in rng.choice(
                    LegacySurveyImage.num_tokens, image_token_count, replace=False
                )
            ),
            matches=matches,
        )
        for _ in range(count)
    ]


def standardized(scores: torch.Tensor) -> torch.Tensor:
    return (scores - scores.mean(dim=1, keepdim=True)) / scores.std(
        dim=1, correction=0, keepdim=True
    )


def every_aion_prediction(mode: str) -> np.ndarray:
    return AION_PREDICTIONS_STORE.prediction(mode, np.arange(galaxy_count()))


def with_spectrum() -> np.ndarray:
    return np.logical_or.reduce(
        [encoding.observed(survey) for survey in SPECTRUM_MODES.values()]
    )


def spectrum_query(galaxy: int, slots: tuple[int, ...]) -> pql.Query:
    survey = next(
        survey
        for survey in SPECTRUM_MODES.values()
        if encoding.observed(survey)[galaxy]
    )
    return pql.Query(galaxy=galaxy, **{f"{survey}_spectrum": slots})


def redshifts() -> np.ndarray:
    columns = dataset().data
    return (
        pc.coalesce(
            columns.column(f"Z{DATASET_DESI_SUFFIX}"),
            columns.column(f"Z{DATASET_SDSS_SUFFIX}"),
        )
        .fill_null(np.nan)
        .to_numpy()
    )


def spectrum(galaxy: int, survey: SpectrumSurvey) -> pa.Table | None:
    cell = dataset().data.column(TOKEN_SURVEYS[survey])[galaxy]
    if not cell.is_valid:
        return None
    return pa.table(samples(cell))


def wavelength(galaxy: int) -> np.ndarray:
    tables = (spectrum(galaxy, survey) for survey in SPECTRUM_MODES.values())
    found = next(table for table in tables if table is not None)
    return found.column("wavelength").to_numpy()


def observed_spectrum_tokens(wavelength: np.ndarray) -> np.ndarray:
    first, last = np.floor(
        (np.array([wavelength.min(), wavelength.max()]) - AION_SPECTRUM_ORIGIN)
        / AION_SPECTRUM_TOKEN_WIDTH
    ).astype(int)
    return np.arange(max(first, 0), min(last, DESISpectrum.num_tokens - 2) + 1)


def environment() -> dict[str, Any]:
    processor = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = {
        key.strip(): value.strip()
        for key, _, value in (line.partition(":") for line in processor.splitlines())
    }
    return {
        "cpu": {
            key: fields.get(key)
            for key in ("vendor_id", "cpu family", "model", "model name")
        },
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "thread_pools": threadpool_info(),
    }


def memory() -> dict[str, float]:
    resident = {"files": 0, "anonymous": 0}
    kind = "anonymous"
    with open("/proc/self/smaps") as smaps:
        for line in smaps:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "Rss:":
                resident[kind] += int(fields[1])
            elif not fields[0].endswith(":"):
                file_backed = len(fields) > 5 and os.path.isfile(fields[5])
                kind = "files" if file_backed else "anonymous"
    return {
        "peak_rss_mib": round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
        "arrow_peak_mib": round(pa.default_memory_pool().max_memory() / 2**20, 1),
        "resident_files_mib": round(resident["files"] / 1024, 1),
        "resident_anonymous_mib": round(resident["anonymous"] / 1024, 1),
    }


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], text=True).strip()


def write_report(path: Path, measured: dict[str, Any]) -> None:
    report = {
        "commit": git("describe", "--always", "--dirty"),
        "revision": DATASET_REVISION,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        **measured,
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {path}")
