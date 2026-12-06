import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from alphauniverse.config import (
    WEMM_DIM,
)
from alphauniverse.encoding.store import rows
from alphauniverse.text_search.build import text_views
from tests.products import GALAXIES, Fakes, write_tokens


class Encoder:
    def encode_document(
        self, documents: list[str], normalize_embeddings: bool
    ) -> np.ndarray:
        return np.array([[len(found)] * WEMM_DIM for found in documents], np.float32)


def parts(products: Fakes) -> pa.Table:
    return pa.concat_tables(products.text_views.views(part) for part in range(2))


@pytest.fixture
def rendered(products: Fakes, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    write_tokens()
    found = []

    def documents(view_type, galaxies, rng, pool):
        found.append(len(galaxies))
        return [f"{view_type} {galaxy} {rng.random()}" for galaxy in galaxies]

    rows = Dataset.from_dict({"galaxy": list(range(GALAXIES))})
    monkeypatch.setattr(text_views, "dataset", lambda: rows)
    monkeypatch.setattr(text_views, "documents", documents)
    monkeypatch.setattr(text_views, "text_model", Encoder)
    monkeypatch.setattr(text_views, "VIEWS_PER_PART", 6)
    monkeypatch.setattr(text_views, "HELD_OUT_GALAXIES", 2)
    return found


def test_text_views_resume_without_redrawing_the_parts_already_written(
    rendered: list[int], products: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming text views writes only missing parts, the same as before, and no held-out galaxy."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_PARTS", 2)

    text_views.generate_text_views()
    written = parts(products)
    del products.text_views.parts[1]
    rendered.clear()
    text_views.generate_text_views()

    assert sum(rendered) == 6
    assert parts(products).equals(written)
    assert not np.isin(rows(written.column("object_id")), text_views.held_out()).any()


def test_held_out_views_are_every_view_type_each_chosen_held_out_galaxy_has(
    rendered: list[int], products: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held-out views cover every available view type of held-out galaxies only."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_PARTS", 0)

    text_views.generate_text_views()

    found = products.text_views.views(None)
    owners = rows(found.column("object_id"))
    galaxies = np.unique(owners)
    available = text_views.weights(galaxies) > 0
    pairs = zip(owners.tolist(), found.column("view_type").to_pylist())
    assert len(galaxies) == 2
    assert np.isin(galaxies, text_views.held_out()).all()
    assert sorted(pairs) == [
        (galaxy, kind)
        for galaxy, row in zip(galaxies.tolist(), available)
        for kind in np.flatnonzero(row).tolist()
    ]
