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
from tests.products import (
    GALAXIES,
    IMAGE_FIELDS,
    SPECTRUM_FIELDS,
    ArrayRows,
    identifiers,
    write_predictions,
)

ACCESSORS = {
    **{accessor: tuple(config.IMAGE_MODES.values()) for accessor in IMAGE_FIELDS},
    **{accessor: tuple(config.SPECTRUM_MODES.values()) for accessor in SPECTRUM_FIELDS},
    "table_values": tuple(config.TABLE_MODES),
}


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
