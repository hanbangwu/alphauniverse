from dataclasses import replace

import numpy as np
import pyarrow as pa
import pytest
import torch

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    MODALITY_MODES,
    VIEW_KINDS,
    VIEW_TYPES,
    WEMM_DIM,
    device,
    tensor,
)
from alphauniverse.encoding.store import rows
from alphauniverse.text_search.artifacts import text_projector, text_views
from tests.products import (
    GALAXIES,
    catalog_source,
    every_row,
    write_means,
    write_tokens,
)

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


def test_identification_is_the_share_of_other_galaxies_a_view_s_own_beats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view type's identification averages, over its views, the share of the other held-out galaxies whose prediction agrees less with the view than its own galaxy's, a tie counting half."""
    galaxies = torch.tensor([2, 5, 7])
    predictions = torch.zeros(9, len(VIEW_TYPES), WEMM_DIM)
    predictions[galaxies, 0] = torch.eye(3, WEMM_DIM)
    predictions[galaxies, 1] = -torch.eye(3, WEMM_DIM)
    predictions[7, 3, 0] = 1
    predictions[5, 3, 0] = 0.5
    owners = torch.tensor([7, 2, 5, 2, 5, 5])
    view_types = torch.tensor([0, 0, 1, 2, 3, 0])
    directions = torch.eye(3, WEMM_DIM)[torch.searchsorted(galaxies, owners)]
    directions[4] = torch.eye(1, WEMM_DIM)[0]
    held = text_projector.HeldOut(galaxies, owners, view_types, directions)

    monkeypatch.setattr(
        text_projector, "predicted", lambda _, chosen: chosen.transpose(0, 1)
    )

    found = text_projector.identification(None, held, predictions)

    np.testing.assert_allclose(found[:4], [1, 0, 0.5, 0.5])
    assert found[4:].isnan().all()


@pytest.fixture
def trained(viewed: Build, monkeypatch: pytest.MonkeyPatch) -> Build:
    """A build whose projector learned from views that identify their type and galaxy."""
    for module in (text_views, text_projector):
        monkeypatch.setattr(module, "TEXT_VIEW_COUNT", 2400)
    monkeypatch.setattr(text_views, "VIEWS_PER_PART", 600)
    monkeypatch.setattr(text_projector, "TRAINING_STEPS", 300)
    monkeypatch.setattr(text_projector, "DECAY", 0.9)
    monkeypatch.setattr(text_projector, "WANDB_MODE", "disabled")
    write_means(
        viewed.whole_mode_index,
        np.random.default_rng(0).standard_normal(
            (GALAXIES, len(MODALITIES), AION_EMBEDDING_DIM)
        ),
    )
    text_projector.train_text_projector(viewed)
    return viewed


def stored_means(build: Build) -> np.ndarray:
    return np.stack(
        [
            tensor(
                every_row(build.whole_mode_index, modality).sort_by("galaxy")["vector"]
            )
            for modality in MODALITIES
        ],
        axis=1,
    ).astype(np.float32)


def test_a_trained_projector_is_standardized_by_training_galaxies_only(
    trained: Build,
) -> None:
    """The stored projector centers and scales its inputs by the training galaxies' means, held-out galaxies left out."""
    network = text_projector.stored_projector(trained.text_projector)

    training = np.delete(stored_means(trained), text_views.held_out(trained), axis=0)
    center = training.mean(axis=0)
    np.testing.assert_allclose(network.offset.cpu().numpy(), center, atol=1e-5)
    np.testing.assert_allclose(
        network.scale.cpu().numpy(),
        np.sqrt(((training - center) ** 2).mean(axis=(0, 2))),
        rtol=1e-4,
    )


def test_a_trained_projector_predicts_each_galaxy_s_own_views(trained: Build) -> None:
    """From a training galaxy's mean vectors, the stored projector predicts its views of each type, less the type's mean over all the training views, rather than another galaxy's."""
    network = text_projector.stored_projector(trained.text_projector)
    views = pa.concat_tables(trained.text_views.views())
    owners = rows(trained.tokens, views.column("object_id"))
    types = views.column("view_type").to_numpy()
    embeddings = tensor(views.column("embedding")).astype(np.float32)
    predictions = (
        text_projector.predicted(
            network, torch.from_numpy(stored_means(trained)).to(device())
        )
        .cpu()
        .numpy()
    )

    for kind in np.unique(types):
        chosen = types == kind
        galaxies, first = np.unique(owners[chosen], return_index=True)
        if len(galaxies) < 4:
            continue
        targets = embeddings[chosen] - embeddings[chosen].mean(axis=0)
        targets = targets[first] / np.linalg.norm(targets[first], axis=1, keepdims=True)
        agreement = targets @ predictions[kind, galaxies].T
        assert (np.diag(agreement) > 0.8).all(), VIEW_TYPES[kind]
        assert (agreement.argmax(axis=1) == np.arange(4)).all(), VIEW_TYPES[kind]
