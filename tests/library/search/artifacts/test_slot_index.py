from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_MODALITIES,
    QUERY_COLUMNS,
    WIDTHS,
    every_mode,
    tensor,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.predictions.store import dense_image_tokens
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from tests.products import (
    GALAXIES,
    fakes,
    using,
    write_predictions,
    write_tokens,
)


@pytest.fixture(scope="module")
def index(random_weights: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        yield products


def menus(index: Build, modality: str) -> pa.Table:
    return pa.Table.from_batches(index.slot_index.batches[modality]).sort_by(
        [("galaxy", "ascending"), ("slot", "ascending")]
    )


def test_every_slot_of_every_galaxy_is_in_exactly_one_cluster_of_its_modality(
    index: Build,
) -> None:
    """Each AION modality's menus hold each of its slots of each galaxy once."""
    for mode, modalities in AION_MODALITIES.items():
        for column, modality in enumerate(modalities):
            found = menus(index, modality)
            slots = range(WIDTHS[mode]) if len(modalities) == 1 else [column]
            assert list(
                zip(found["galaxy"].to_pylist(), found["slot"].to_pylist())
            ) == [(galaxy, slot) for galaxy in range(GALAXIES) for slot in slots]


@pytest.mark.parametrize(
    ("mode", "modality", "column"),
    [("ls_image", "tok_image", None), ("hsc_table", "tok_a_y", 4)],
)
def test_a_slot_vector_is_its_modality_s_embeddings_weighted_by_its_prediction(
    index: Build, mode: str, modality: str, column: int | None
) -> None:
    """A slot's vector is AION's token embedding table, as stored, weighted by the slot's predicted distribution, normalized."""
    rows = index.predictions.take(np.arange(GALAXIES), every_mode(QUERY_COLUMNS))
    if column is None:
        probabilities = dense_image_tokens(rows, "ls", slice(None))
    else:
        probabilities = rows.table_values(mode)[:, column : column + 1]
    table = encode_module.model().encoder_embeddings[modality].token_emb.weight
    expected = probabilities @ table.half().float().numpy(force=True)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)

    found = tensor(menus(index, modality).column("vector"))

    np.testing.assert_allclose(
        found, expected.reshape(len(found), -1), rtol=0, atol=2e-3
    )


def test_each_slot_is_in_the_cluster_of_its_nearest_centroid(index: Build) -> None:
    """Menus are written in cluster order: each slot's batch is its most similar centroid's."""
    for modality in ("tok_image", "tok_spectrum_desi", "tok_z"):
        centroids = index.slot_index.arrays[f"{modality}_centroids"].astype(np.float32)
        for cluster, batch in enumerate(index.slot_index.batches[modality]):
            vectors = tensor(pa.table(batch).column("vector")).astype(np.float32)
            similarities = vectors @ centroids.T
            assert (similarities[:, cluster] >= similarities.max(axis=1) - 1e-2).all()
