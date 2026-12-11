from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aion.codecs.preprocessing.image import RescaleToLegacySurvey
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage
from scipy.special import log_softmax

from alphauniverse.config import (
    HSC_BANDS,
    IMAGE_MODES,
    LS_BANDS,
    REDSHIFT,
    device,
)
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.artifacts import aion_predictions
from alphauniverse.predictions.artifacts import predictions as predictions_module
from tests.products import IMAGE_FIELDS, ArrayRows

VOCABULARY = MODALITY_INFO["tok_image"]["vocab_size"]


def image_rows(log_probabilities: np.ndarray) -> ArrayRows:
    stored = predictions_module.image_token_codes(log_probabilities)
    shapes = {name: values.reshape(1, *values.shape) for name, values in stored.items()}
    return ArrayRows(
        {
            (accessor, survey): shapes[name]
            for survey in IMAGE_MODES.values()
            for accessor, (name, _) in IMAGE_FIELDS.items()
        },
        np.array(["galaxy-0"]),
    )


def test_an_image_aion_prediction_of_certain_codes_is_the_codec_s_decoding_of_them(
    random_weights: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With every token certain, an image prediction equals the codec's own decoding, in the survey's bands and units."""
    monkeypatch.setattr(
        RescaleToLegacySurvey,
        "_reverse_zeropoint",
        RescaleToLegacySurvey.convert_zeropoint,
        raising=False,
    )
    codes = np.random.default_rng(0).integers(
        VOCABULARY, size=LegacySurveyImage.num_tokens
    )
    logits = np.full((LegacySurveyImage.num_tokens, VOCABULARY), -np.inf, np.float32)
    logits[np.arange(LegacySurveyImage.num_tokens), codes] = 0
    rows = image_rows(logits)
    for mode, survey in IMAGE_MODES.items():
        image = aion_predictions.decoder(mode)

        found = aion_predictions.image_aion_predictions(image, rows, survey)

        with torch.inference_mode():
            expected = image.decode(
                torch.from_numpy(codes)[None].to(device()),
                bands=HSC_BANDS if survey == "hsc" else LS_BANDS,
            ).flux
        np.testing.assert_allclose(
            found, expected.cpu().numpy(), rtol=1e-5, atol=1e-6, err_msg=mode
        )


@pytest.mark.parametrize(
    ("decoded", "expected"),
    [
        ([1.0, 2.0, 3.0, 1e9], [1.0, 2.0, 3.0, 3.0]),
        ([1.0, 2.0, np.nan, np.nan], [1.0, 2.0, 2.0, np.nan]),
    ],
)
def test_a_scalar_codec_s_open_top_bin_takes_its_lower_edge(
    decoded: list[float], expected: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scalar codec's open-ended top bin is valued at its lower edge, not infinity."""
    quantizer = SimpleNamespace(
        codebook_size=len(decoded), decode=torch.tensor(decoded).__getitem__
    )
    monkeypatch.setattr(
        aion_predictions, "loaded", lambda _: SimpleNamespace(quantizer=quantizer)
    )

    found = aion_predictions.bin_values(REDSHIFT)

    np.testing.assert_array_equal(found[0, : len(decoded)], expected)
    assert np.isnan(found[0, len(decoded) :]).all()


def test_quantiles_skip_bins_without_a_value() -> None:
    """Quantiles skip bins the codec gives no value."""
    values = np.array([[1.0, 3.0, np.nan, 5.0]], np.float32)
    probabilities = np.array([[[0.2, 0.2, 0.5, 0.1]]], np.float32)

    found = [
        aion_predictions.quantiles(probabilities, values, share)
        for share in (0.16, 0.5, 0.84)
    ]

    np.testing.assert_array_equal(found, [[[1.0]], [[3.0]], [[5.0]]])


class Fixed:
    def __init__(self, value: float) -> None:
        self.value = value

    def random(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.full(shape, self.value)


def test_draws_at_either_end_of_the_unit_interval_skip_entries_of_zero_probability() -> (
    None
):
    """Sampling never draws a zero-probability entry, even at the ends of the unit interval."""
    probabilities = np.array([[0.0, 0.5, 0.0, 0.5], [0.3, 0.7, 0.0, 0.0]], np.float32)

    for value in (0.0, np.nextafter(1.0, 0.0)):
        found = aion_predictions.drawn(torch.from_numpy(probabilities), Fixed(value))

        assert probabilities[np.arange(len(probabilities)), found.numpy()].all()


@pytest.mark.parametrize("survey", IMAGE_MODES.values())
def test_image_codes_drawn_from_the_tail_are_never_a_cell_s_stored_codes(
    monkeypatch: pytest.MonkeyPatch, survey: str
) -> None:
    """Codes drawn from the tail skip the stored top codes and stay in the vocabulary."""
    rng = np.random.default_rng(0)
    rows = image_rows(
        log_softmax(rng.standard_normal((LegacySurveyImage.num_tokens, VOCABULARY)))
    )
    codes, probabilities, spread = predictions.query_image_tokens(
        rows, survey, slice(None)
    )
    tail_only = (
        codes,
        0 * probabilities,
        np.full_like(spread, 1 / VOCABULARY),
    )
    monkeypatch.setattr(predictions, "query_image_tokens", lambda *_: tail_only)

    found = aion_predictions.sampled_image_codes(rows, survey, rng)

    found = found.cpu().numpy()
    assert not (found[..., None] == codes).any()
    assert found.min() >= 0 and found.max() < VOCABULARY
    assert len(np.unique(found)) > codes.shape[-1]
