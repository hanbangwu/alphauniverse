import numpy as np

from alphauniverse.config import tensor
from alphauniverse.search.store import SLOT_MENU, IndexFiles


def test_an_index_reads_back_only_the_clusters_asked_for(root: str) -> None:
    """Menus read back every column of the named clusters, in cluster order."""
    rng = np.random.default_rng(0)
    clusters = [
        {
            "galaxy": rng.integers(0, 100, size),
            "slot": rng.integers(0, 100, size),
            "vector": rng.random((size, 768)).astype(np.float16),
        }
        for size in (2, 0, 3, 1)
    ]
    IndexFiles(root, "slot", SLOT_MENU).save_menus("tok_z", clusters)

    found = IndexFiles(root, "slot", SLOT_MENU).menus("tok_z", [2, 0])

    for name in ("galaxy", "slot"):
        np.testing.assert_array_equal(
            found[name].to_numpy(),
            np.concatenate([clusters[0][name], clusters[2][name]]),
        )
    np.testing.assert_array_equal(
        tensor(found["vector"]),
        np.concatenate([clusters[0]["vector"], clusters[2]["vector"]]),
    )
