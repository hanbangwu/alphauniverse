from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_MODALITIES,
    QUERY_COLUMNS,
    TOP_CODES,
    WIDTHS,
    every_mode,
    tensor,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.search.artifacts import menus as menus_module
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from tests.products import (
    GALAXIES,
    dense,
    every_row,
    fakes,
    using,
    write_predictions,
    write_tokens,
)


@pytest.fixture(scope="module")
def index(shallow: None) -> Iterator[Build]:
    with using(fakes()) as products, pytest.MonkeyPatch.context() as patch:
        patch.setattr(menus_module, "CHUNK", 3)
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        yield products


def menus(index: Build, modality: str) -> pa.Table:
    return every_row(index.slot_index, modality).sort_by(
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


@pytest.mark.parametrize("mode", AION_MODALITIES)
def test_a_slot_vector_is_its_modality_s_embeddings_weighted_by_its_prediction(
    index: Build, mode: str
) -> None:
    """In every AION modality a slot's vector is AION's token embedding table for it, weighted by the slot's predicted distribution, normalized, and the master menu keeps that table for the modality."""
    rows = index.predictions.take(np.arange(GALAXIES), every_mode(QUERY_COLUMNS))
    probabilities = dense(rows, index.predictions, mode, TOP_CODES)
    modalities = AION_MODALITIES[mode]
    for column, modality in enumerate(modalities):
        table = encode_module.model().encoder_embeddings[modality].token_emb.weight
        span = slice(None) if len(modalities) == 1 else slice(column, column + 1)
        embedding = table.half().numpy(force=True)
        expected = probabilities[:, span] @ embedding.astype(np.float64)
        expected /= np.linalg.norm(expected, axis=-1, keepdims=True)

        found = tensor(menus(index, modality).column("vector"))

        np.testing.assert_allclose(
            found, expected.reshape(found.shape), rtol=0, atol=2e-3, err_msg=modality
        )
        np.testing.assert_array_equal(
            index.slot_index.master_menu()[f"{modality}_embedding"],
            embedding,
            err_msg=modality,
        )
