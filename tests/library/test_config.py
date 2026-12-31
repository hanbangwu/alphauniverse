from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse import config


def test_arrays_read_back_as_written_even_from_strided_views(root: str) -> None:
    """Arrays read back with their values and dtypes, even when written from a transposed view."""
    rng = np.random.default_rng(0)
    arrays = {
        "layers.0.weight": rng.random((3, 2), np.float32).T,
        "scale": rng.random(4),
    }

    config.save_arrays(root, "text_projector", arrays)

    found = config.load_arrays(root, "text_projector")
    assert found.keys() == arrays.keys()
    for name, value in arrays.items():
        np.testing.assert_array_equal(found[name], value)
        assert found[name].dtype == value.dtype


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


def test_a_table_interrupted_while_written_does_not_exist(root: str) -> None:
    """A table whose writing raises is not left behind."""
    schema = pa.schema([pa.field("galaxy", pa.int64())])

    with (
        pytest.raises(RuntimeError),
        config.table_writer(root, "tokens", schema) as writer,
    ):
        writer.write_batch(pa.record_batch({"galaxy": [0]}, schema=schema))
        raise RuntimeError

    assert not Path(config.artifact(root, "tokens")).exists()


def test_each_catalog_column_is_read_as_the_aion_modality_of_the_same_name() -> None:
    """Every catalog column is paired with AION's modality for that quantity."""
    for values in (config.LS_TABLE_VALUES, config.HSC_TABLE_VALUES):
        for modality, column in values:
            assert column.partition("-")[0] == modality.name
