from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse import config
from alphauniverse.config import MODES
from alphauniverse.predictions import store as predictions_store
from alphauniverse.predictions.store import (
    AionPredictionFiles,
    PredictionFiles,
    PredictionRows,
)
from alphauniverse.search.store import SLOT_MENU, IndexFiles
from alphauniverse.text_search.artifacts.text_projector import TextProjectorFiles
from tests.products import (
    GALAXIES,
    IMAGE_FIELDS,
    SPECTRUM_FIELDS,
    ArrayRows,
    FakeIndex,
    forget,
    identifiers,
    write_predictions,
)

ACCESSORS = {
    **{accessor: tuple(config.IMAGE_MODES.values()) for accessor in IMAGE_FIELDS},
    **{accessor: tuple(config.SPECTRUM_MODES.values()) for accessor in SPECTRUM_FIELDS},
    "table_values": tuple(config.TABLE_MODES),
}


@pytest.fixture
def root(tmp_path: Path) -> Iterator[str]:
    forget()
    yield str(tmp_path / "build")
    forget()


def assert_same_rows(found: PredictionRows, expected: ArrayRows) -> None:
    assert found.num_rows == expected.num_rows
    assert found.object_ids().to_pylist() == expected.object_ids().to_pylist()
    for accessor, keys in ACCESSORS.items():
        for key in keys:
            values = getattr(found, accessor)(key)
            reference = getattr(expected, accessor)(key)
            assert values.dtype == reference.dtype, (accessor, key)
            np.testing.assert_array_equal(values, reference, err_msg=accessor)


def test_stored_predictions_read_back_as_written_in_batches_and_any_order(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every accessor gives the written values and dtypes, whole, in batches, taken in any order and sliced."""
    monkeypatch.setattr(predictions_store, "PREDICTION_BATCH", 4)
    records = write_predictions(PredictionFiles(root), GALAXIES)
    expected = ArrayRows.from_records(records)
    stored = PredictionFiles(root)

    columns = ("object_id", *config.every_mode(config.QUERY_COLUMNS))
    galaxies = np.array([4, 0, 5, 2])

    assert stored.count() == GALAXIES
    start = 0
    for batch in stored.batches(columns):
        assert_same_rows(batch, expected.slice(start, batch.num_rows))
        start += batch.num_rows
    assert start == GALAXIES
    assert_same_rows(stored.take(galaxies, columns), expected.taken(galaxies))
    assert_same_rows(
        stored.take(galaxies, columns).slice(1, 2), expected.taken(galaxies[1:3])
    )


def test_aion_predictions_read_back_as_written_in_any_order(root: str) -> None:
    """AION predictions written in batches read back per mode for any galaxies."""
    rng = np.random.default_rng(0)
    values = {mode: rng.random((GALAXIES, 2, 3)).astype(np.float32) for mode in MODES}
    with AionPredictionFiles(root).writer() as writer:
        for start in (0, 4):
            rows = slice(start, start + 4)
            writer.write(
                pa.array(identifiers(GALAXIES)[rows]),
                {mode: found[rows] for mode, found in values.items()},
            )

    for mode, found in values.items():
        np.testing.assert_array_equal(
            AionPredictionFiles(root).prediction(mode, [5, 1]), found[[5, 1]]
        )


def test_projector_weights_read_back_as_written_even_from_strided_views(
    root: str,
) -> None:
    """TextProjector weights read back with their values and dtypes, even when written from a transposed view."""
    rng = np.random.default_rng(0)
    weights = {
        "layers.0.weight": rng.random((3, 2), np.float32).T,
        "scale": rng.random(4),
    }

    TextProjectorFiles(root).save(weights)

    found = TextProjectorFiles(root).weights()
    assert found.keys() == weights.keys()
    for name, value in weights.items():
        np.testing.assert_array_equal(found[name], value)
        assert found[name].dtype == value.dtype


def test_an_index_reads_back_only_the_clusters_asked_for(root: str) -> None:
    """The master menu reads back as written, and menus read back the named clusters, in cluster order, as the fake holds them."""
    rng = np.random.default_rng(0)
    arrays = {"tok_z_centroids": rng.random((3, 768)).astype(np.float16)}
    clusters = [
        {
            "galaxy": rng.integers(0, GALAXIES, size),
            "slot": np.zeros(size, np.int16),
            "vector": rng.random((size, 768)).astype(np.float16),
        }
        for size in (2, 0, 3)
    ]
    stored = IndexFiles(root, "slot", SLOT_MENU)
    fake = FakeIndex(SLOT_MENU)
    for index in (stored, fake):
        index.save_master_menu(arrays)
        index.save_menus("tok_z", clusters)

    found = stored.master_menu()
    assert found.keys() == arrays.keys()
    np.testing.assert_array_equal(found["tok_z_centroids"], arrays["tok_z_centroids"])
    assert stored.menus("tok_z", [2, 0]).equals(fake.menus("tok_z", [2, 0]))
    assert stored.menus("tok_z", [2, 0]).num_rows == 5


def test_a_table_written_as_several_fragments_keeps_every_row_in_order(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Batches flushed as separate fragments, and those left over at the end, are committed as one table in the order written."""
    schema = pa.schema([pa.field("galaxy", pa.int64())])
    batches = [
        pa.record_batch({"galaxy": np.arange(start, start + 2)}, schema=schema)
        for start in range(0, 10, 2)
    ]
    monkeypatch.setattr(config, "FRAGMENT_BYTES", 2 * batches[0].nbytes)

    with config.table_writer(root, "tokens", schema) as writer:
        for batch in batches:
            writer.write_batch(batch)

    stored = config.stored_table(root, "tokens")
    assert len(stored.get_fragments()) == 3
    assert stored.to_table().column("galaxy").to_pylist() == list(range(10))


def test_a_product_interrupted_while_written_does_not_exist(root: str) -> None:
    """A product whose writing raises is not left behind."""
    with pytest.raises(RuntimeError), PredictionFiles(root).writer():
        raise RuntimeError

    assert not Path(root, "probabilities.lance").exists()
