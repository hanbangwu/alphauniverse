"""Run the benchmarks on Modal against the artifacts on the volume.

``modal run -m benchmarks.modal_app::speed`` runs asv on the checked-out repository,
the CPU benchmarks on a copy of the website's serving machine and the embedding
benchmarks on a copy of its embedding GPU, and writes their results to ``results/``. ``modal run -m benchmarks.modal_app::<quality benchmark>``
logs a quality benchmark to W&B.
"""

import subprocess
from pathlib import Path

import modal

import benchmarks.predictions.aion_prediction_quality
import benchmarks.slot_level_search.slot_level_search_quality
import benchmarks.text_search.text_search_quality
from benchmarks.common import commit, log_run
from modal_app import CACHE_PATH, build_image, cache_volume, environment

app = modal.App("alphauniverse-benchmarks")

REPOSITORY = "/repository"
RESULTS = Path("results")
VOLUME = {
    "volumes": {CACHE_PATH: cache_volume},
    "env": {"ALPHAUNIVERSE_DATA_DIR": f"{CACHE_PATH}/artifacts"},
}
DATA = VOLUME | {
    "image": build_image.add_local_python_source("benchmarks", "modal_app"),
    "secrets": [
        modal.Secret.from_name("wandb-secret"),
        modal.Secret.from_name("huggingface-secret"),
    ],
}
SPEED = VOLUME | {
    "image": modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands("git config --global --add safe.directory '*'")
    .uv_sync(groups=["build"], extra_options="--no-dev")
    .env(
        environment
        | {
            "PYTHONPATH": f"{REPOSITORY}/src:{REPOSITORY}",
            "ASV_PYTHONPATH": f"{REPOSITORY}/src:{REPOSITORY}",
        }
    )
    .add_local_dir(
        ".",
        REPOSITORY,
        copy=True,
        ignore=[".venv", "results", "wandb", ".cache", "docs/_build", "**/__pycache__"],
    ),
    "secrets": [modal.Secret.from_name("huggingface-secret")],
}
CPU = {"cpu": 8, "memory": (8 * 1024, 32 * 1024)}
SERVING = {"cpu": 8, "memory": (4 * 1024, 32 * 1024)}
SERVING_ENVIRONMENT = {"OPENBLAS_NUM_THREADS": "1"}
EMBEDDER = {"gpu": "L4", "cpu": 2, "memory": (8 * 1024, 32 * 1024)}
CPU_BENCHMARKS = (
    r"^(slot_level_search|whole_mode_search|query_maps)\."
    r"|^text_search\.text_search_performance\.(timeraw_text_vectors$|TextRanking\.)"
)
GPU_BENCHMARKS = (
    r"^text_search\.text_search_performance\.(timeraw_text_model$|TextEmbedding\.)"
)


def asv(machine: str, benchmarks: str) -> dict[str, bytes]:
    subprocess.run(
        ["asv", "machine", "--yes", "--machine", machine], cwd=REPOSITORY, check=True
    )
    subprocess.run(
        [
            "asv",
            "run",
            "--set-commit-hash",
            "HEAD",
            "--machine",
            machine,
            "--bench",
            benchmarks,
        ],
        cwd=REPOSITORY,
        check=True,
    )
    results = Path(REPOSITORY, RESULTS)
    return {
        str(path.relative_to(results)): path.read_bytes()
        for path in results.rglob("*")
        if path.is_file()
    }


@app.function(
    **(SPEED | {"env": SPEED["env"] | SERVING_ENVIRONMENT}),
    **SERVING,
    timeout=2 * 60 * 60,
)
def time_on_cpu() -> dict[str, bytes]:
    return asv("modal-serving-cpu", CPU_BENCHMARKS)


@app.function(**SPEED, **EMBEDDER, timeout=60 * 60)
def time_on_gpu() -> dict[str, bytes]:
    return asv("modal-l4", GPU_BENCHMARKS)


@app.local_entrypoint()
def speed() -> None:
    for run in (time_on_cpu.spawn(), time_on_gpu.spawn()):
        for name, content in run.get().items():
            path = RESULTS / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            print(f"wrote {path}")


@app.function(**DATA, **CPU, timeout=6 * 60 * 60)
def measure_slot_level_search_quality(sample: int, checkout: str) -> None:
    log_run(
        "slot_level_search_quality",
        checkout,
        benchmarks.slot_level_search.slot_level_search_quality.benchmark_slot_level_search_quality(
            sample
        ),
    )


@app.local_entrypoint()
def slot_level_search_quality(
    sample: int = benchmarks.slot_level_search.slot_level_search_quality.SAMPLE,
) -> None:
    measure_slot_level_search_quality.remote(sample, commit())


@app.function(**DATA, gpu="L4", cpu=4, memory=(16 * 1024, 32 * 1024), timeout=30 * 60)
def measure_aion_prediction_quality(checkout: str) -> None:
    log_run(
        "aion_prediction_quality",
        checkout,
        benchmarks.predictions.aion_prediction_quality.measure(),
    )


@app.local_entrypoint()
def aion_prediction_quality() -> None:
    measure_aion_prediction_quality.remote(commit())


@app.function(**DATA, **EMBEDDER, timeout=60 * 60)
def measure_text_search_quality(checkout: str) -> None:
    log_run(
        "text_search_quality",
        checkout,
        benchmarks.text_search.text_search_quality.benchmark_text_search_quality(),
    )


@app.local_entrypoint()
def text_search_quality() -> None:
    measure_text_search_quality.remote(commit())
