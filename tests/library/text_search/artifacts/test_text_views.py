from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import VIEW_TYPES, WEMM_DIM
from alphauniverse.encoding.store import rows
from alphauniverse.text_search.artifacts import text_views
from tests.products import catalog_source, write_tokens


class Encoder:
    def encode_document(
        self, documents: list[str], normalize_embeddings: bool
    ) -> np.ndarray:
        return np.array([[len(found)] * WEMM_DIM for found in documents], np.float32)


def parts(build: Build) -> pa.Table:
    return pa.concat_tables(build.text_views.views())


@pytest.fixture
def viewed(products: Build, monkeypatch: pytest.MonkeyPatch) -> Build:
    write_tokens(products.tokens)

    def documents(build, view_type, galaxies, rng, pool):
        return [f"{view_type} {galaxy} {rng.random()}" for galaxy in galaxies]

    monkeypatch.setattr(text_views, "documents", documents)
    monkeypatch.setattr(text_views, "text_model", Encoder)
    monkeypatch.setattr(text_views, "VIEWS_PER_PART", 6)
    monkeypatch.setattr(text_views, "HELD_OUT_GALAXIES", 2)
    return replace(products, source=catalog_source())


def test_text_view_parts_hold_no_held_out_galaxy(
    viewed: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every part's views belong to training galaxies only."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 12)

    text_views.generate_text_views(viewed)

    owners = rows(viewed.tokens, parts(viewed).column("object_id"))
    assert not np.isin(owners, text_views.held_out(viewed)).any()


def test_held_out_views_are_every_view_type_each_chosen_held_out_galaxy_has(
    viewed: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held-out views cover every available view type of held-out galaxies only."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 0)

    text_views.generate_text_views(viewed)

    found = viewed.text_views.held_out()
    owners = rows(viewed.tokens, found.column("object_id"))
    galaxies = np.unique(owners)
    available = text_views.weights(viewed, galaxies) > 0
    pairs = zip(owners.tolist(), found.column("view_type").to_pylist())
    assert len(galaxies) == 2
    assert np.isin(galaxies, text_views.held_out(viewed)).all()
    assert sorted(pairs) == [
        (galaxy, kind)
        for galaxy, row in zip(galaxies.tolist(), available)
        for kind in np.flatnonzero(row).tolist()
    ]


def test_an_observed_catalog_column_without_a_value_has_no_observed_view(
    viewed: Build,
) -> None:
    """A galaxy observed by a survey gets no observed view of a catalog column it has no value for, and keeps the others."""
    found = text_views.weights(viewed, np.array([0, 2]))

    missing = VIEW_TYPES.index(("observed", "tok_a_y"))
    present = VIEW_TYPES.index(("observed", "tok_a_z"))
    np.testing.assert_array_equal(found[:, missing], [0, 1])
    np.testing.assert_array_equal(found[:, present], [1, 1])
