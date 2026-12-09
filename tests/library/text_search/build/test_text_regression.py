import math
from itertools import combinations

import numpy as np
import pyarrow as pa
import pytest
import torch

from alphauniverse.build import Build
from alphauniverse.config import (
    GRAM_NAMES,
    MODES,
    VIEW_COMBINATIONS,
    VIEW_TYPES,
    WEMM_DIM,
)
from alphauniverse.text_search.build import text_regression, text_views
from tests.products import GALAXIES, identifiers, write_tokens


def identity_bases(width: int) -> dict[str, torch.Tensor]:
    return {
        "components": torch.eye(width).expand(len(VIEW_TYPES), -1, -1),
        "center": torch.zeros(len(VIEW_TYPES), width),
        "scale": torch.ones(len(VIEW_TYPES), width),
        "offset": torch.zeros(len(GRAM_NAMES)),
        "projection": torch.eye(len(GRAM_NAMES))[:, :width],
    }


def test_a_prediction_s_coefficients_are_what_the_network_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Predicted text embeddings map back to exactly the coefficients the network returned."""
    monkeypatch.setattr(text_regression, "TEXT_RANK", 3)
    generator = torch.Generator().manual_seed(0)
    kinds = len(VIEW_TYPES)
    components = torch.linalg.qr(torch.randn(kinds, 12, 3, generator=generator)).Q
    bases = identity_bases(3) | {
        "components": components.transpose(1, 2),
        "center": torch.randn(kinds, 12, generator=generator),
        "scale": torch.rand(kinds, 3, generator=generator) + 0.5,
    }
    rows = torch.randn(4, len(GRAM_NAMES), generator=generator)
    present = torch.ones(4, len(GRAM_NAMES))

    def network(condition, present, kind):
        return condition + kind[:, None]

    found = text_regression.predicted(network, bases, rows, present)

    conditions = text_regression.condition(rows, present, bases)
    for kind in (0, kinds - 1):
        view_types = torch.full((4,), kind)
        torch.testing.assert_close(
            text_regression.coefficients(bases, view_types, found[kind]),
            conditions + kind,
        )


def test_a_masked_block_does_not_reach_the_condition() -> None:
    """A token embedding block marked absent has no effect on the regression's input."""
    generator = torch.Generator().manual_seed(0)
    rows = torch.randn(4, len(GRAM_NAMES) * 3, generator=generator)
    bases = {
        "offset": torch.randn(rows.shape[1]),
        "projection": torch.randn(rows.shape[1], 5),
    }
    present = torch.ones(4, len(GRAM_NAMES))
    present[:, 2] = 0
    changed = rows.clone()
    changed[:, 6:9] = torch.randn(4, 3, generator=generator)

    torch.testing.assert_close(
        text_regression.condition(rows, present, bases),
        text_regression.condition(changed, present, bases),
    )


def test_a_view_type_too_rare_for_its_own_basis_gets_its_mode_s() -> None:
    """A view type with too few views gets a basis fitted on its mode's views, keeping its own mean."""
    counts = torch.full((len(VIEW_TYPES),), 200)
    rare = VIEW_TYPES.index(("observed", "sdss_spectrum"))
    counts[rare] = 3
    view_types = torch.repeat_interleave(torch.arange(len(VIEW_TYPES)), counts)
    embeddings = torch.randn(len(view_types), WEMM_DIM)

    bases = text_regression.fitted_bases(view_types, embeddings)

    components = bases["components"][rare]
    torch.testing.assert_close(
        components @ components.T,
        torch.eye(text_regression.TEXT_RANK),
        atol=5e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        bases["mean"][rare], embeddings[view_types == rare].mean(dim=0)
    )


def test_training_draws_every_view_type_a_galaxy_has_equally_often(
    products: Build,
) -> None:
    """Training weights undo sampling weights, so every view type a galaxy has counts equally."""
    write_tokens(products.tokens)
    drawn = text_views.weights(products, np.arange(GALAXIES))

    found = (
        drawn * text_regression.training_weights(torch.arange(len(VIEW_TYPES))).numpy()
    )

    np.testing.assert_allclose(found[drawn > 0], 1)


def test_a_galaxy_s_text_vectors_do_not_depend_on_its_batch(
    products: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A galaxy's text vectors are the same whichever batch computes them."""
    for name, value in {
        "TEXT_RANK": 3,
        "TEXT_CONDITION": 4,
        "HIDDEN": 8,
        "GALAXIES": 2,
    }.items():
        monkeypatch.setattr(text_regression, name, value)
    rng = np.random.default_rng(0)
    kinds = len(VIEW_TYPES)
    width = len(GRAM_NAMES) * 2
    products.text_regression.save(
        {
            "components": rng.standard_normal((kinds, 3, WEMM_DIM), np.float32),
            "center": rng.standard_normal((kinds, WEMM_DIM), np.float32),
            "scale": rng.uniform(0.5, 1.5, (kinds, 3)).astype(np.float32),
            "offset": rng.standard_normal(width, np.float32),
            "projection": rng.standard_normal((width, 4), np.float32),
        },
        {
            name: value.numpy()
            for name, value in text_regression.Regression().state_dict().items()
        },
    )
    joint = rng.standard_normal((5, width), np.float32)
    products.joint_embedding.save(pa.array(identifiers(len(joint))), joint)
    queries = rng.standard_normal((4, WEMM_DIM)).astype(np.float32)
    monkeypatch.setattr(
        text_regression, "generic_queries", lambda: [str(index) for index in range(4)]
    )
    monkeypatch.setattr(
        text_regression,
        "embed_queries",
        lambda texts: queries[[int(text) for text in texts]],
    )

    text_regression.generate_text_vectors(products)

    stored = products.text_vectors.vectors()
    network, bases = text_regression.stored_regression(products.text_regression)
    joint = torch.from_numpy(products.joint_embedding.embedding())
    alone = text_regression.predicted_vectors(network, bases, joint, torch.tensor([3]))
    assert stored.shape == (5, len(MODES), WEMM_DIM)
    np.testing.assert_allclose(stored[3], alone[0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        products.text_vectors.query_mean(),
        queries.mean(axis=0),
    )


def test_mode_weights_give_each_mode_its_shapley_value() -> None:
    """Text contributions split each view type's score among modes by Shapley value."""
    contributions = torch.randn(
        len(VIEW_TYPES), generator=torch.Generator().manual_seed(0)
    )
    required = [set(VIEW_COMBINATIONS.get(name, (name,))) for _, name in VIEW_TYPES]

    def value(modes: set[str]) -> float:
        kinds = [kind for kind, needed in enumerate(required) if needed <= modes]
        return float(contributions[kinds].sum()) / len(VIEW_TYPES)

    expected = []
    for mode in MODES:
        others = [other for other in MODES if other != mode]
        expected.append(
            sum(
                math.factorial(size)
                * math.factorial(len(MODES) - size - 1)
                / math.factorial(len(MODES))
                * (value({*chosen, mode}) - value(set(chosen)))
                for size in range(len(MODES))
                for chosen in combinations(others, size)
            )
        )

    found = contributions @ text_regression.mode_weights()

    np.testing.assert_allclose(found.numpy(), expected, rtol=2e-6)
