from dataclasses import replace

import numpy as np
import pytest
import torch

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    MODALITY_MODES,
    VIEW_KINDS,
    VIEW_TYPES,
)
from alphauniverse.text_search.artifacts import text_projector, text_views
from tests.products import GALAXIES, catalog_source, write_tokens

MODALITIES = list(MODALITY_MODES)


@pytest.fixture
def network() -> text_projector.TextProjector:
    torch.manual_seed(0)
    found = text_projector.TextProjector().eval()
    found.standardize(torch.randn(5, len(MODALITIES), AION_EMBEDDING_DIM))
    return found


def test_training_draws_every_view_type_a_galaxy_has_equally_often(
    products: Build,
) -> None:
    """Training weights undo sampling weights, so every view type a galaxy has counts equally."""
    write_tokens(products.tokens)
    drawn = text_views.weights(
        replace(products, source=catalog_source()), np.arange(GALAXIES)
    )

    found = (
        drawn * text_projector.training_weights(torch.arange(len(VIEW_TYPES))).numpy()
    )

    np.testing.assert_allclose(found[drawn > 0], 1)


def test_a_view_type_s_prediction_reads_only_its_own_modality(
    network: text_projector.TextProjector,
) -> None:
    """Changing a galaxy's mean vector in one AION modality changes the predictions of that modality's view types only."""
    means = torch.randn(3, len(MODALITIES), AION_EMBEDDING_DIM)
    changed = means.clone()
    modality = MODALITIES.index("tok_a_y")
    changed[:, modality] = torch.randn(3, AION_EMBEDDING_DIM)

    moved = (
        (
            text_projector.predicted(network, means)
            - text_projector.predicted(network, changed)
        )
        .abs()
        .amax(dim=(1, 2))
    )

    own = torch.tensor([name == "tok_a_y" for _, name in VIEW_TYPES])
    assert (moved[own] > 0).all()
    assert (moved[~own] == 0).all()


def test_a_galaxy_s_vector_in_a_modality_is_the_mean_over_its_view_kinds(
    network: text_projector.TextProjector,
) -> None:
    """A galaxy's text vector in an AION modality averages the predictions of that modality's observed, AION prediction and sample views."""
    means = torch.randn(3, len(MODALITIES), AION_EMBEDDING_DIM)
    predictions = text_projector.predicted(network, means)

    found = text_projector.modality_vectors(network, means)

    modality = "tok_spectrum_sdss"
    kinds = [VIEW_TYPES.index((kind, modality)) for kind in VIEW_KINDS]
    torch.testing.assert_close(
        found[:, MODALITIES.index(modality)], predictions[kinds].mean(dim=0)
    )
