import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal
import numpy as np

from alphauniverse.config import DATASET_REVISION, SEED
from benchmarks.common import environment, git, memory
from modal_app import CACHE_PATH, build_image, cache_volume
from server.config import server_artifact

app = modal.App("alphauniverse-projection")
image = build_image.add_local_python_source("modal_app")

NEIGHBORS = (15, 100)
SIZE = 10_000
REPORT = Path("docs/benchmarks/projection_quality.json")


def preservation(embedded: np.ndarray, projected: np.ndarray, count: int) -> float:
    from sklearn.neighbors import NearestNeighbors

    high = (
        NearestNeighbors(n_neighbors=count, metric="cosine")
        .fit(embedded)
        .kneighbors(return_distance=False)
    )
    low = (
        NearestNeighbors(n_neighbors=count)
        .fit(projected)
        .kneighbors(return_distance=False)
    )
    shared = [
        len(np.intersect1d(near, far)) for near, far in zip(high, low, strict=True)
    ]
    return float(np.mean(shared)) / count


@app.function(
    image=image,
    cpu=16,
    memory=(16 * 1024, 64 * 1024),
    timeout=3 * 60 * 60,
    volumes={CACHE_PATH: cache_volume},
)
def benchmark_projection_quality() -> dict[str, Any]:
    import torch
    from sklearn.manifold import trustworthiness

    from alphauniverse.config import device, galaxy_count
    from server.projection.build.parametric_umap import (
        ParametricUMAP,
        embedding_count,
        scan,
    )

    _, embedded = scan(
        galaxy_count(),
        np.random.default_rng(SEED).choice(embedding_count(), SIZE, replace=False),
    )

    saved = torch.load(server_artifact("parametric_umap"), map_location=device())
    model = ParametricUMAP(saved["dim"]).to(device())
    model.load_state_dict(saved["state"])
    projected = model.eval().transform(embedded)

    return {
        "environment": environment(),
        "size": SIZE,
        "neighbors": {
            count: {
                "preservation": round(preservation(embedded, projected, count), 4),
                "trustworthiness": round(
                    float(
                        trustworthiness(
                            embedded, projected, n_neighbors=count, metric="cosine"
                        )
                    ),
                    4,
                ),
            }
            for count in NEIGHBORS
        },
        "memory": memory(),
    }


@app.local_entrypoint()
def main() -> None:
    report = {
        "commit": git("describe", "--always", "--dirty"),
        "revision": DATASET_REVISION,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        **benchmark_projection_quality.remote(),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {REPORT}")
