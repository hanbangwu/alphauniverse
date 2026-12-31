import numpy as np
import pytest

from alphauniverse.config import AION_EMBEDDING_DIM, tensor
from alphauniverse.search.artifacts import menus
from alphauniverse.search.store import WHOLE_MODE_MENU
from tests.products import FakeIndex

ROWS = 60


def test_each_row_is_written_whole_to_the_cluster_of_its_nearest_centroid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every row is in one cluster, its most similar centroid's, with its columns kept together, though rows are assigned a block at a time."""
    monkeypatch.setattr(menus, "ASSIGNED", 7)
    directions = np.random.default_rng(0).standard_normal((ROWS, AION_EMBEDDING_DIM))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions.astype(np.float16)
    index = FakeIndex(WHOLE_MODE_MENU)

    centroids = menus.write_menus(
        index,
        "tok_z",
        directions,
        {"galaxy": np.arange(ROWS), "vector": directions},
    )

    nearest = (directions.astype(np.float32) @ centroids.T.astype(np.float32)).argmax(
        axis=1
    )
    seen = []
    for cluster in range(len(centroids)):
        found = index.menus("tok_z", [cluster])
        galaxies = found["galaxy"].to_numpy()
        assert (nearest[galaxies] == cluster).all()
        np.testing.assert_array_equal(tensor(found["vector"]), directions[galaxies])
        seen.extend(galaxies.tolist())
    assert sorted(seen) == list(range(ROWS))
