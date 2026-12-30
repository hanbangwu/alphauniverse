from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_MODALITIES,
    MODALITY_MODES,
    QUERY_COLUMNS,
    every_mode,
    tensor,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.predictions.store import dense_image_tokens
from alphauniverse.search.artifacts.whole_mode_index import (
    generate_whole_mode_index,
    stored_means,
)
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
        generate_whole_mode_index(products)
        yield products


def menus(index: Build, modality: str) -> pa.Table:
    return pa.Table.from_batches(index.whole_mode_index.batches[modality]).sort_by(
        "galaxy"
    )


def test_every_galaxy_is_in_exactly_one_cluster_of_every_modality(
    index: Build,
) -> None:
    """Each AION modality's menus hold each galaxy once."""
    for modalities in AION_MODALITIES.values():
        for modality in modalities:
            assert menus(index, modality)["galaxy"].to_pylist() == list(range(GALAXIES))


@pytest.mark.parametrize(
    ("mode", "modality", "column"),
    [("ls_image", "tok_image", None), ("hsc_table", "tok_a_y", 4)],
)
def test_a_galaxy_s_vector_is_the_mean_of_its_modality_s_weighted_embeddings(
    index: Build, mode: str, modality: str, column: int | None
) -> None:
    """A galaxy's vector is the mean over the modality's slots of AION's token embedding table, as stored, weighted by each slot's predicted distribution, unnormalized."""
    rows = index.predictions.take(np.arange(GALAXIES), every_mode(QUERY_COLUMNS))
    if column is None:
        probabilities = dense_image_tokens(rows, "ls", slice(None))
    else:
        probabilities = rows.table_values(mode)[:, column : column + 1]
    table = encode_module.model().encoder_embeddings[modality].token_emb.weight
    expected = (probabilities @ table.half().float().numpy(force=True)).mean(axis=1)

    found = tensor(menus(index, modality).column("vector"))

    np.testing.assert_allclose(found, expected, rtol=1e-2, atol=1e-3)


def test_stored_means_put_every_modality_s_vectors_back_in_galaxy_order(
    index: Build,
) -> None:
    """Means read back from the index sit at each galaxy's row and each AION modality's position, though the menus hold them in cluster order."""
    found = stored_means(index.whole_mode_index, GALAXIES)

    for position, modality in enumerate(MODALITY_MODES):
        np.testing.assert_array_equal(
            found[:, position], tensor(menus(index, modality).column("vector"))
        )
