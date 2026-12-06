from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse import config
from alphauniverse.config import GRAM_NAMES, MODES, TEXT_VIEWS, WEMM_DIM
from alphauniverse.encoding.store import CellFiles
from alphauniverse.predictions.build.embeddings import (
    JointEmbeddingFiles,
    TokenEmbeddingFiles,
)
from alphauniverse.predictions.build.grams import GramFiles
from alphauniverse.predictions.store import (
    AionPredictionFiles,
    PredictionFiles,
    PredictionRows,
)
from alphauniverse.predictions.whole_mode import TokenSearchFiles
from alphauniverse.search.store import SlotIndexFiles
from alphauniverse.text_search.build.text_regression import TextRegressionFiles
from alphauniverse.text_search.build.text_views import TextViewFiles
from alphauniverse.text_search.text_search import TextVectorFiles
from tests.products import (
    COVERAGE,
    GALAXIES,
    IMAGE_FIELDS,
    SPECTRUM_FIELDS,
    ArrayRows,
    FakeSlotIndex,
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


@pytest.fixture(autouse=True)
def build_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(config, "BUILD_DIR", tmp_path / "build")
    forget()
    yield tmp_path / "build"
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


def test_stored_cells_read_back_as_written() -> None:
    """A store reads back each galaxy's id and cells, null where unobserved, in order."""
    write_tokens()
    stored = CellFiles("tokens")

    assert stored.count() == GALAXIES
    assert stored.object_ids().to_pylist() == identifiers(GALAXIES)
    for survey, present in COVERAGE.items():
        found = stored.cells(survey).to_pylist()
        assert [cell is not None for cell in found] == present


def test_stored_predictions_read_back_as_written_in_batches_and_any_order() -> None:
    """Every accessor gives the written values and dtypes, whole, in batches, taken in any order and sliced."""
    records = write_predictions(GALAXIES)
    expected = ArrayRows.from_records(records)
    stored = PredictionFiles()

    batches = stored.batches()
    galaxies = np.array([4, 0, 5, 2])

    assert stored.count() == GALAXIES
    assert [batch.num_rows for batch in batches] == [4, 2]
    for start, batch in zip((0, 4), batches, strict=True):
        assert_same_rows(batch, expected.slice(start, batch.num_rows))
    assert_same_rows(stored.take(galaxies), expected.taken(galaxies))
    assert_same_rows(stored.take(galaxies).slice(1, 2), expected.taken(galaxies[1:3]))


def test_a_spectrum_basis_reads_back_as_written() -> None:
    """Each spectrum survey's mean and directions read back as written."""
    rng = np.random.default_rng(0)
    fitted = {
        survey: (rng.random(4), rng.random((5, 4)).T.copy().T)
        for survey in config.SPECTRUM_MODES.values()
    }
    PredictionFiles().save_basis(fitted)

    for survey, pair in fitted.items():
        for found, expected in zip(PredictionFiles().basis(survey), pair, strict=True):
            np.testing.assert_array_equal(found, expected)


def test_aion_predictions_read_back_as_written_in_any_order() -> None:
    """AION predictions written in batches read back per mode for any galaxies."""
    rng = np.random.default_rng(0)
    values = {mode: rng.random((GALAXIES, 2, 3)).astype(np.float32) for mode in MODES}
    with AionPredictionFiles().writer() as writer:
        for start in (0, 4):
            rows = slice(start, start + 4)
            writer.write(
                pa.array(identifiers(GALAXIES)[rows]),
                {mode: found[rows] for mode, found in values.items()},
            )

    for mode, found in values.items():
        np.testing.assert_array_equal(
            AionPredictionFiles().prediction(mode, [5, 1]), found[[5, 1]]
        )


def test_named_arrays_read_back_as_written_even_from_strided_views() -> None:
    """Grams, token embeddings, regression and query mean read back with their values and dtypes, even when written from a transposed view."""
    rng = np.random.default_rng(0)
    gram = rng.random((3, 3), np.float32).T
    parts = {
        "queries": rng.random((2, 3), np.float32).T,
        "singular_values": rng.random(3),
    }
    bases = {"mean": rng.random((2, 4), np.float32)}
    weights = {"layers.0.weight": rng.random((3, 2), np.float32).T}
    mean = rng.random(WEMM_DIM, np.float32)

    GramFiles().save(GRAM_NAMES[0], gram)
    TokenEmbeddingFiles().save(GRAM_NAMES[0], parts)
    TextRegressionFiles().save(bases, weights)
    TextVectorFiles().save_query_mean(mean)

    for found, expected in (
        ({"gram": GramFiles().gram(GRAM_NAMES[0])}, {"gram": gram}),
        (TokenEmbeddingFiles().parts(GRAM_NAMES[0]), parts),
        (TextRegressionFiles().bases(), bases),
        (TextRegressionFiles().weights(), weights),
        ({"mean": TextVectorFiles().query_mean()}, {"mean": mean}),
    ):
        assert found.keys() == expected.keys()
        for name, value in expected.items():
            np.testing.assert_array_equal(found[name], value)
            assert found[name].dtype == value.dtype


def test_per_galaxy_tables_read_back_as_written() -> None:
    """Token search, joint embedding and text vectors read back as written."""
    rng = np.random.default_rng(0)
    ids = pa.array(identifiers(GALAXIES))
    search = {
        "queries": rng.random((GALAXIES, 3), np.float32),
        "galleries": rng.random((GALAXIES, 3), np.float32),
        "offsets": rng.random(GALAXIES, np.float32),
    }
    joint = rng.random((GALAXIES, 4), np.float32)
    vectors = rng.random((GALAXIES, len(MODES), 2), np.float32)

    TokenSearchFiles().save(GRAM_NAMES[0], ids, search)
    JointEmbeddingFiles().save(ids, joint)
    TextVectorFiles().save_vectors(ids, vectors)

    found = TokenSearchFiles().parts(GRAM_NAMES[0])
    for part, expected in search.items():
        np.testing.assert_array_equal(found[part], expected)
    np.testing.assert_array_equal(JointEmbeddingFiles().embedding(), joint)
    np.testing.assert_array_equal(TextVectorFiles().vectors(), vectors)


def test_a_slot_index_reads_back_only_the_clusters_asked_for(build_dir: Path) -> None:
    """The master menu reads back as written, and menus read back the named clusters, in the order named, as the fake holds them."""
    rng = np.random.default_rng(0)
    arrays = {"tok_z_centroids": rng.random((3, 768)).astype(np.float16)}
    clusters = [
        (
            rng.integers(0, GALAXIES, size),
            np.zeros(size, np.int16),
            rng.random((size, 768)).astype(np.float16),
        )
        for size in (2, 0, 3)
    ]
    stored, fake = SlotIndexFiles(str(build_dir)), FakeSlotIndex()
    for index in (stored, fake):
        index.save_master_menu(arrays)
        with index.menu_writer("tok_z") as writer:
            for cluster in clusters:
                writer.write(*cluster)

    found = stored.master_menu()
    assert found.keys() == arrays.keys()
    np.testing.assert_array_equal(found["tok_z_centroids"], arrays["tok_z_centroids"])
    assert stored.menus("tok_z", [2, 0]).equals(fake.menus("tok_z", [2, 0]))
    assert stored.menus("tok_z", [2, 0]).num_rows == 5


def test_text_view_parts_exist_only_once_written_and_read_back_apart() -> None:
    """Each text view part, and the held-out views, exists once written and reads back alone."""
    views = {
        part: pa.table(
            {
                "object_id": [f"galaxy-{part}"],
                "view_type": pa.array([1], pa.int8()),
                "embedding": [np.full(WEMM_DIM, part or 0, np.float16)],
            },
            schema=TEXT_VIEWS,
        )
        for part in (None, 0, 1)
    }
    stored = TextViewFiles()
    assert not any(stored.exists(part) for part in views)

    for part, table in views.items():
        stored.save(part, table)

    for part, table in views.items():
        assert stored.exists(part)
        assert stored.views(part).equals(table)


def test_a_product_interrupted_while_written_does_not_exist() -> None:
    """A product whose writing raises is not left behind."""
    with pytest.raises(RuntimeError), PredictionFiles().writer():
        raise RuntimeError

    assert not config.stored("probabilities")
