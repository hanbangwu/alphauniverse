import numpy as np
import pytest
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import HSCImage, LegacySurveyImage, SDSSSpectrum, Z

from alphauniverse.build import Build
from alphauniverse.config import (
    HSC_TABLE_VALUES,
    KEPT,
    LS_TABLE_VALUES,
    QUERY_COLUMNS,
    REDSHIFT,
    STORE_COLUMNS,
    TOP_CODES,
    device,
    every_mode,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.encoding.store import galaxy_rows
from alphauniverse.predictions.artifacts import predictions as predictions_module
from tests.products import (
    COVERAGE,
    TOKEN_COUNTS,
    identifiers,
    observed_galaxies,
    write_tokens,
)


@pytest.fixture(scope="module")
def distributions() -> np.ndarray:
    return np.random.default_rng(0).dirichlet(
        np.full(MODALITY_INFO["tok_spectrum_desi"]["vocab_size"], 0.1), size=600
    )


def test_spectrum_token_basis_from_moments_matches_a_direct_principal_component_analysis(
    distributions: np.ndarray,
) -> None:
    """The streamed moments give the same basis as a PCA on all distributions at once."""
    moments = predictions_module.Moments()
    moments.add(distributions[:250])
    moments.add(distributions[250:])

    mean, directions = moments.basis()

    _, _, reference = np.linalg.svd(
        distributions - distributions.mean(axis=0), full_matrices=False
    )
    np.testing.assert_allclose(mean, distributions.mean(axis=0))
    np.testing.assert_allclose(
        np.abs(np.sum(directions[:10] * reference[:10], axis=1)), 1, atol=1e-9
    )


def test_spectrum_token_coefficients_round_to_within_half_a_step_of_the_projection(
    distributions: np.ndarray,
) -> None:
    """Quantized spectrum coefficients are within half a step of the exact projection."""
    moments = predictions_module.Moments()
    moments.add(distributions)
    mean, directions = moments.basis()

    quantized, offsets, steps = predictions_module.coefficients(
        distributions[:5], mean, directions
    )

    projected = (distributions[:5] - mean) @ directions.T
    error = np.abs(offsets[:, None] + quantized * steps[:, None] - projected)
    assert np.all(error <= steps[:, None] * 0.5001)


@pytest.mark.parametrize("redshift", [None, [7]])
def test_a_stored_cell_s_tokens_go_to_the_modality_at_their_place(
    redshift: list[int] | None,
) -> None:
    """AION is given an image cell's first 576 tokens as the image and each later one as its catalog value, a spectrum whole, and nothing for a survey without a cell."""
    width = LegacySurveyImage.num_tokens
    row = {survey: None for survey in STORE_COLUMNS} | {
        "hsc": list(range(TOKEN_COUNTS["hsc"])),
        "sdss": list(range(TOKEN_COUNTS["sdss"])),
        REDSHIFT: redshift,
    }

    found = predictions_module.inputs(row)

    assert {key: slot[0].tolist() for key, slot in found.items()} == {
        HSCImage.token_key: list(range(width)),
        **{
            modality.token_key: [width + place]
            for place, (modality, _) in enumerate(HSC_TABLE_VALUES)
        },
        SDSSSpectrum.token_key: list(range(TOKEN_COUNTS["sdss"])),
        **({} if redshift is None else {Z.token_key: redshift}),
    }


def test_aion_s_predictions_recognize_the_galaxy_they_are_of() -> None:
    """For a real galaxy, AION's most probable code at a slot is the slot's own token far more often than its neighbors', and each catalog prediction puts at least twice the probability chance would near the galaxy's own value."""
    row = observed_galaxies().slice(0, 1).to_pylist()[0]
    groups = encode_module.tokenize(row)
    tokens = {key: slot for group in groups.values() for key, slot in group.items()}

    found = predictions_module.predictions(tokens, predictions_module.TARGETS)

    for keys, factor in (
        (predictions_module.IMAGES, 1.1),
        (predictions_module.SPECTRA, 4),
    ):
        for key in keys.values():
            own = tokens[key][0, -len(found[key]) :].cpu().numpy()
            best = found[key].argmax(axis=-1)
            hits = (best == own).mean()
            assert hits > 0.1, key
            for shift in (-1, 1):
                assert hits > factor * (best == np.roll(own, shift)).mean(), key
    for modality, _ in (*LS_TABLE_VALUES, *HSC_TABLE_VALUES, (Z, None)):
        key = modality.token_key
        own = tokens[key].item()
        near = np.exp(found[key][0, max(own - 64, 0) : own + 65]).sum()
        assert near > 0.25, key


def test_one_batched_decode_matches_decoding_each_block_of_slots_alone(
    shallow: None,
) -> None:
    """Decoding all target blocks at once equals decoding each block alone."""
    aion = encode_module.model()
    rng = np.random.default_rng(0)
    row = {
        survey: rng.integers(1024, size=TOKEN_COUNTS[survey])
        for survey in STORE_COLUMNS
    }
    encoded, encoder_mask, _ = encode_module.context(predictions_module.inputs(row))

    batched = predictions_module.decode(
        encoded, encoder_mask, predictions_module.TARGETS
    )

    for key, positions in predictions_module.TARGETS.items():
        embedding = aion.decoder_embeddings[key]
        order = torch.randperm(
            len(positions),
            generator=torch.Generator().manual_seed(predictions_module.SEED),
        )
        states = torch.empty(len(positions), encoded.shape[-1], device=device())
        for start in range(0, len(positions), predictions_module.CHUNK):
            chosen = order[start : start + predictions_module.CHUNK]
            with (
                torch.inference_mode(),
                torch.autocast(device().type, dtype=torch.float16),
            ):
                decoded = aion._decode(
                    encoded,
                    encoder_mask,
                    aion.mask_token.expand(1, len(chosen), -1),
                    embedding.pos_emb[:, torch.as_tensor(positions)[chosen]]
                    + embedding.mod_emb,
                    torch.zeros(
                        1, len(chosen), len(chosen), dtype=torch.bool, device=device()
                    ),
                )
            states[chosen] = decoded[0].float()
        with torch.inference_mode():
            alone = torch.log_softmax(embedding.forward_logits(states), dim=-1)
        np.testing.assert_allclose(batched[key], alone.cpu().numpy(), atol=2e-3)


def test_stored_image_codes_are_the_most_probable_in_order_with_their_probabilities_and_the_mass_left() -> (
    None
):
    """Stored image codes are the most probable in order, with their probabilities and the mass outside them."""
    log_probabilities = np.log(
        np.random.default_rng(2).dirichlet(
            np.full(MODALITY_INFO["tok_image"]["vocab_size"], 0.5), size=3
        )
    ).astype(np.float32)

    stored = predictions_module.image_token_codes(log_probabilities)

    codes = np.concatenate([stored["codes"], stored["query_codes"]], axis=1)
    exact = np.exp(np.take_along_axis(log_probabilities, codes.astype(np.intp), axis=1))
    np.testing.assert_array_equal(
        codes, np.argsort(-log_probabilities, axis=1)[:, :TOP_CODES]
    )
    np.testing.assert_array_equal(stored["probabilities"], exact[:, :KEPT])
    np.testing.assert_allclose(
        stored["query_probabilities"], exact[:, KEPT:], rtol=np.finfo(np.float16).eps
    )
    np.testing.assert_allclose(
        stored["rest"], 1 - exact[:, :KEPT].sum(axis=1), rtol=1e-6
    )
    np.testing.assert_allclose(stored["tails"], 1 - exact.sum(axis=1), rtol=1e-6)


def test_probabilities_below_float32_range_are_stored_as_zero() -> None:
    """Probabilities below float32's normal range are stored as exact zeros."""
    log_probabilities = np.full(
        (1, MODALITY_INFO["tok_image"]["vocab_size"]), -95, dtype=np.float32
    )
    log_probabilities[0, 0] = 0

    stored = predictions_module.image_token_codes(log_probabilities)

    np.testing.assert_array_equal(stored["probabilities"], [[1] + [0] * (KEPT - 1)])
    np.testing.assert_array_equal(stored["rest"], [0])
    np.testing.assert_array_equal(stored["tails"], [0])


def test_each_galaxy_s_predictions_are_stored_under_its_own_surveys_and_columns(
    shallow: None, products: Build
) -> None:
    """Building the predictions stores what AION predicts from each galaxy's own tokens, in galaxy order, under the survey and column it is for."""
    count = 3
    write_tokens(
        products.tokens, {survey: seen[:count] for survey, seen in COVERAGE.items()}
    )

    predictions_module.generate_predictions(products)

    stored = products.predictions.take(
        range(count), ("object_id", *every_mode(QUERY_COLUMNS))
    )
    assert stored.object_ids().to_pylist() == identifiers(count)
    for galaxy, row in enumerate(galaxy_rows(products.tokens)):
        expected = {
            key: np.exp(found)
            for key, found in predictions_module.predictions(
                predictions_module.inputs(row), predictions_module.TARGETS
            ).items()
        }
        for mode, keys in (
            (REDSHIFT, (predictions_module.REDSHIFT_KEY,)),
            ("ls_table", predictions_module.TABLE_VALUES["ls"]),
            ("hsc_table", predictions_module.TABLE_VALUES["hsc"]),
        ):
            np.testing.assert_allclose(
                stored.table_values(mode)[galaxy],
                np.concatenate([expected[key] for key in keys]),
                rtol=1e-6,
                err_msg=mode,
            )
        for survey, key in predictions_module.IMAGES.items():
            np.testing.assert_array_equal(
                stored.image_codes(survey)[galaxy, :, 0], expected[key].argmax(axis=-1)
            )
        for survey, key in predictions_module.SPECTRA.items():
            mean, directions = products.predictions.basis(survey)
            steps = stored.spectrum_steps(survey)[galaxy, :, None]
            found = (
                stored.spectrum_offsets(survey)[galaxy, :, None]
                + stored.spectrum_coefficients(survey)[galaxy] * steps
            )
            error = np.abs(found - (expected[key] - mean) @ directions.T)
            assert (error <= steps * 0.51).all(), survey
