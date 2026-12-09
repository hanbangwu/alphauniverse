import numpy as np
import pytest
from aion.modalities import LegacySurveyImage

from alphauniverse.build import Build
from alphauniverse.config import TOKEN_GRAMS
from alphauniverse.predictions.build import grams
from tests.products import GALAXIES, write_predictions, write_tokens


@pytest.fixture
def stored(products: Build) -> Build:
    write_tokens(products.tokens)
    write_predictions(products.predictions, GALAXIES)
    return products


def test_each_stored_gram_holds_every_galaxy_s_row_across_tiles(
    stored: Build,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tiling the gram computation places every block, including the transposed ones, where it belongs."""
    monkeypatch.setattr(grams, "ROWS", 4 * LegacySurveyImage.num_tokens)

    grams.generate_token_grams(stored)

    for mode, names in TOKEN_GRAMS.items():
        forms = grams.forms(stored, mode)
        everyone = forms.dense(slice(None))
        for name, expected in zip(names, grams.scores(everyone, everyone, forms)):
            np.testing.assert_allclose(
                stored.grams.gram(name),
                expected,
                rtol=1e-6,
                err_msg=name,
            )
