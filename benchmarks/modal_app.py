"""Run each benchmark on Modal against the artifacts on the volume, and write its report
here: ``modal run -m benchmarks.modal_app::<benchmark>``.
"""

from typing import Any

import modal

import benchmarks.mode_search.mode_search_performance
import benchmarks.mode_search.retrieval_quality
import benchmarks.mode_search.token_embedding_quality
import benchmarks.predictions.aion_prediction_quality
import benchmarks.predictions.compression_quality
import benchmarks.query_maps.query_map_performance
import benchmarks.search.search_performance
import benchmarks.search.search_quality
import benchmarks.text_search.text_search_performance
import benchmarks.text_search.text_search_quality
from benchmarks.common import write_report
from modal_app import CACHE_PATH, build_image, cache_volume

app = modal.App("alphauniverse-benchmarks")

DATA = {
    "image": build_image.add_local_python_source("benchmarks", "modal_app"),
    "volumes": {CACHE_PATH: cache_volume},
    "env": {"ALPHAUNIVERSE_DATA_DIR": f"{CACHE_PATH}/artifacts"},
}
CPU = {"cpu": 8, "memory": (8 * 1024, 32 * 1024)}
TEXT = {"gpu": "L40S", "cpu": 16, "memory": (16 * 1024, 64 * 1024)}


@app.function(**DATA, **CPU, timeout=6 * 60 * 60)
def measure_search_performance(
    sources: dict[str, bytes], order: list[str], runs: int
) -> dict[str, Any]:
    return benchmarks.search.search_performance.benchmark_search_performance(
        sources, order, runs
    )


@app.local_entrypoint()
def search_performance(runs: int = benchmarks.search.search_performance.RUNS) -> None:
    benchmarks.search.search_performance.main(runs, measure_search_performance.remote)


@app.function(
    **DATA, gpu="L4", cpu=16, memory=(32 * 1024, 128 * 1024), timeout=6 * 60 * 60
)
def measure_search_quality(sample: int) -> dict[str, Any]:
    return benchmarks.search.search_quality.benchmark_search_quality(sample)


@app.local_entrypoint()
def search_quality(sample: int = benchmarks.search.search_quality.SAMPLE) -> None:
    write_report(
        benchmarks.search.search_quality.REPORT, measure_search_quality.remote(sample)
    )


@app.function(**DATA, **CPU, timeout=60 * 60)
def measure_query_map_performance(runs: int) -> dict[str, Any]:
    return benchmarks.query_maps.query_map_performance.benchmark_query_map_performance(
        runs
    )


@app.local_entrypoint()
def query_map_performance(
    runs: int = benchmarks.query_maps.query_map_performance.RUNS,
) -> None:
    write_report(
        benchmarks.query_maps.query_map_performance.REPORT,
        measure_query_map_performance.remote(runs),
    )


@app.function(**DATA, **CPU, timeout=60 * 60)
def measure_mode_search_performance(runs: int) -> dict[str, Any]:
    return benchmarks.mode_search.mode_search_performance.benchmark_mode_search_performance(
        runs
    )


@app.local_entrypoint()
def mode_search_performance(
    runs: int = benchmarks.mode_search.mode_search_performance.RUNS,
) -> None:
    write_report(
        benchmarks.mode_search.mode_search_performance.REPORT,
        measure_mode_search_performance.remote(runs),
    )


@app.function(**DATA, gpu="H100", cpu=4, memory=(8 * 1024, 32 * 1024), timeout=60 * 60)
def measure_token_embedding_quality() -> dict[str, Any]:
    return benchmarks.mode_search.token_embedding_quality.measure()


@app.local_entrypoint()
def token_embedding_quality() -> None:
    write_report(
        benchmarks.mode_search.token_embedding_quality.REPORT,
        measure_token_embedding_quality.remote(),
    )


@app.function(
    **DATA, gpu="H100", cpu=4, memory=(16 * 1024, 64 * 1024), timeout=2 * 60 * 60
)
def measure_retrieval_quality() -> dict[str, Any]:
    return benchmarks.mode_search.retrieval_quality.measure()


@app.local_entrypoint()
def retrieval_quality() -> None:
    write_report(
        benchmarks.mode_search.retrieval_quality.REPORT,
        measure_retrieval_quality.remote(),
    )


@app.function(**DATA, gpu="L4", cpu=4, memory=(16 * 1024, 32 * 1024), timeout=60 * 60)
def measure_aion_prediction_quality() -> dict[str, Any]:
    return benchmarks.predictions.aion_prediction_quality.measure()


@app.local_entrypoint()
def aion_prediction_quality() -> None:
    write_report(
        benchmarks.predictions.aion_prediction_quality.REPORT,
        measure_aion_prediction_quality.remote(),
    )


@app.function(
    **DATA, gpu="L4", cpu=16, memory=(32 * 1024, 128 * 1024), timeout=24 * 60 * 60
)
def measure_compression_quality(name: str, sample: int, queries: int) -> dict[str, Any]:
    return benchmarks.predictions.compression_quality.measure(name, sample, queries)


@app.local_entrypoint()
def compression_quality(
    sample: int = benchmarks.predictions.compression_quality.SAMPLE,
    queries: int = benchmarks.predictions.compression_quality.QUERIES,
    modes: str = "",
) -> None:
    names = benchmarks.predictions.compression_quality.mode_names(modes)
    measured = measure_compression_quality.starmap(
        (name, sample, queries) for name in names
    )
    write_report(
        benchmarks.predictions.compression_quality.REPORT,
        {"modes": dict(zip(names, measured, strict=True))},
    )


@app.function(**DATA, **TEXT, timeout=2 * 60 * 60)
def measure_text_search_quality() -> dict[str, Any]:
    return benchmarks.text_search.text_search_quality.benchmark_text_search_quality()


@app.local_entrypoint()
def text_search_quality() -> None:
    write_report(
        benchmarks.text_search.text_search_quality.REPORT,
        measure_text_search_quality.remote(),
    )


@app.function(**DATA, **TEXT, timeout=60 * 60)
def measure_text_search_performance(runs: int) -> dict[str, Any]:
    return benchmarks.text_search.text_search_performance.benchmark_text_search_performance(
        runs
    )


@app.local_entrypoint()
def text_search_performance(
    runs: int = benchmarks.text_search.text_search_performance.RUNS,
) -> None:
    write_report(
        benchmarks.text_search.text_search_performance.REPORT,
        measure_text_search_performance.remote(runs),
    )
