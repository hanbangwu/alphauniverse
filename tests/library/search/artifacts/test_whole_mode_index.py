from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_MODALITIES,
    MODALITY_MODES,
    QUERY_COLUMNS,
    TOP_CODES,
    every_mode,
    tensor,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.search.artifacts import menus as menus_module
from alphauniverse.search.artifacts.whole_mode_index import (
    generate_whole_mode_index,
    stored_means,
)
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
        generate_whole_mode_index(products)
        yield products


def menus(index: Build, modality: str) -> pa.Table:
    return every_row(index.whole_mode_index, modality).sort_by("galaxy")


@pytest.mark.parametrize("mode", AION_MODALITIES)
def test_a_galaxy_s_vector_is_the_mean_of_its_modality_s_weighted_embeddings(
    index: Build, mode: str
) -> None:
    """In every AION modality a galaxy's vector is the mean over the modality's slots of AION's token embedding table for it, as stored, weighted by each slot's predicted distribution, unnormalized."""
    rows = index.predictions.take(np.arange(GALAXIES), every_mode(QUERY_COLUMNS))
    probabilities = dense(rows, index.predictions, mode, TOP_CODES)
    modalities = AION_MODALITIES[mode]
    for column, modality in enumerate(modalities):
        table = encode_module.model().encoder_embeddings[modality].token_emb.weight
        span = slice(None) if len(modalities) == 1 else slice(column, column + 1)
        weighted = probabilities[:, span] @ table.half().double().numpy(force=True)

        found = tensor(menus(index, modality).column("vector"))

        np.testing.assert_allclose(
            found, weighted.mean(axis=1), rtol=1e-2, atol=1e-3, err_msg=modality
        )


def test_stored_means_put_every_modality_s_vectors_back_in_galaxy_order(
    index: Build,
) -> None:
    """Means read back from the index sit at each galaxy's row and each AION modality's position, though the menus hold them in cluster order."""
    found = stored_means(index.whole_mode_index, GALAXIES)

    for position, modality in enumerate(MODALITY_MODES):
        np.testing.assert_array_equal(
            found[:, position], tensor(menus(index, modality).column("vector"))
        )
