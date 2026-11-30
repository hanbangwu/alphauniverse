from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alphauniverse import config
from alphauniverse.config import galaxy_count
from scripts.fixture import build, forget, identifiers
from server import config as server_config
from server.config import server_artifact
from server.projection.build import parametric_umap as umap_module
from server.projection.build.parametric_umap import stream

GALAXIES = 4
PROJECTIONS = ("mean_points", "full_points")


@pytest.fixture(scope="module")
def runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[list[dict[str, pa.Table]]]:
    with pytest.MonkeyPatch.context() as patch:
        directory = tmp_path_factory.mktemp("umap")
        patch.setattr(config, "BUILD_DIR", directory)
        patch.setattr(server_config, "SERVER_DIR", directory)
        patch.setattr(umap_module, "WANDB_MODE", "disabled")
        patch.setattr(umap_module, "EPOCHS", 1)
        try:
            build(directory, GALAXIES)
            tables = []
            for _ in range(2):
                for role in PROJECTIONS:
                    server_artifact(role).unlink()
                umap_module.generate_projections()
                tables.append(
                    {role: pq.read_table(server_artifact(role)) for role in PROJECTIONS}
                )
            yield tables
        finally:
            forget()


def test_each_galaxy_gets_one_mean_point_in_galaxy_order(
    runs: list[dict[str, pa.Table]],
) -> None:
    mean_points = runs[0]["mean_points"]

    assert mean_points.column("object_id").to_pylist() == identifiers(GALAXIES)


def test_projections_are_deterministic(runs: list[dict[str, pa.Table]]) -> None:
    first, second = runs

    for role in first:
        assert first[role].equals(second[role])


def test_scan_returns_each_chosen_embedding_in_the_order_asked(tree: Path) -> None:
    streamed = np.concatenate([values for _, _, values in stream()])
    chosen = np.random.default_rng(0).permutation(len(streamed))[: len(streamed) // 3]

    _, taken = umap_module.scan(galaxy_count(), chosen)

    np.testing.assert_array_equal(taken, streamed[chosen])


def test_scan_rejects_a_sample_past_the_streamed_embeddings(tree: Path) -> None:
    with pytest.raises(ValueError, match="streamed embeddings"):
        umap_module.scan(galaxy_count(), np.array([umap_module.embedding_count()]))
