from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse import config
from alphauniverse.config import MODES, TEXT_VIEWS, WEMM_DIM
from alphauniverse.encoding.store import CellFiles
from alphauniverse.predictions import store as predictions_store
from alphauniverse.predictions.store import (
    AionPredictionFiles,
    PredictionFiles,
    PredictionRows,
)
from alphauniverse.search.store import SLOT_MENU, IndexFiles
from alphauniverse.text_search.artifacts.text_projector import TextProjectorFiles
from alphauniverse.text_search.artifacts.text_views import TextViewFiles
from tests.products import (
    COVERAGE,
    GALAXIES,
    IMAGE_FIELDS,
    SPECTRUM_FIELDS,
    ArrayRows,
    FakeIndex,
    forget,
    identifiers,
    write_predictions,
    write_tokens,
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


def test_stored_cells_read_back_as_written(root: str) -> None:
    """A store reads back each galaxy's id and cells, null where unobserved, in order."""
    write_tokens(CellFiles(root, "tokens"))
    stored = CellFiles(root, "tokens")

    assert stored.count() == GALAXIES
    assert stored.object_ids().to_pylist() == identifiers(GALAXIES)
    for survey, present in COVERAGE.items():
        found = stored.cells(survey).to_pylist()
        assert [cell is not None for cell in found] == present


def test_stored_predictions_read_back_as_written_in_batches_and_any_order(
    root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every accessor gives the written values and dtypes, whole, in batches, taken in any order and sliced."""
    monkeypatch.setattr(predictions_store, "PREDICTION_BATCH", 4)
    records = write_predictions(PredictionFiles(root), GALAXIES)
    expected = ArrayRows.from_records(records)
    stored = PredictionFiles(root)

    batches = list(stored.batches())
    galaxies = np.array([4, 0, 5, 2])

    assert stored.count() == GALAXIES
    assert [batch.num_rows for batch in batches] == [4, 2]
    for start, batch in zip((0, 4), batches, strict=True):
        assert_same_rows(batch, expected.slice(start, batch.num_rows))
    assert_same_rows(stored.take(galaxies), expected.taken(galaxies))
    assert_same_rows(stored.take(galaxies).slice(1, 2), expected.taken(galaxies[1:3]))


def test_a_spectrum_basis_reads_back_as_written(root: str) -> None:
    """Each spectrum survey's mean and directions read back as written."""
    rng = np.random.default_rng(0)
    fitted = {
        survey: (rng.random(4), rng.random((5, 4)).T.copy().T)
        for survey in config.SPECTRUM_MODES.values()
    }
    PredictionFiles(root).save_basis(fitted)

    for survey, pair in fitted.items():
        for found, expected in zip(
            PredictionFiles(root).basis(survey), pair, strict=True
        ):
            np.testing.assert_array_equal(found, expected)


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


def test_text_views_read_back_in_order_and_held_out_views_apart(root: str) -> None:
    """Appended text views read back in order, and the held-out views alone."""
    held, *parts = (
        pa.table(
            {
                "object_id": [f"galaxy-{part}"],
                "view_type": pa.array([1], pa.int8()),
                "embedding": [np.full(WEMM_DIM, part, np.float16)],
            },
            schema=TEXT_VIEWS,
        )
        for part in range(3)
    )
    stored = TextViewFiles(root)

    stored.save_held_out(held)
    for table in parts:
        stored.append(table)

    assert stored.held_out().equals(held)
    assert pa.concat_tables(stored.views()).equals(pa.concat_tables(parts))


def test_a_product_interrupted_while_written_does_not_exist(root: str) -> None:
    """A product whose writing raises is not left behind."""
    with pytest.raises(RuntimeError), PredictionFiles(root).writer():
        raise RuntimeError

    assert not Path(root, "probabilities.lance").exists()
