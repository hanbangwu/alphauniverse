import numpy as np
import pytest
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage

from alphauniverse.config import (
    KEPT,
    REDSHIFT,
    STORE_COLUMNS,
    TOP_CODES,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.predictions.artifacts import predictions as predictions_module
from tests.products import TOKEN_COUNTS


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
def test_a_redshift_token_joins_the_context_only_where_the_galaxy_has_one(
    redshift: list[int] | None,
) -> None:
    """The redshift token enters AION's input only for galaxies with a usable redshift."""
    row = {survey: None for survey in STORE_COLUMNS} | {
        "ls": list(range(LegacySurveyImage.num_tokens + 12)),
        REDSHIFT: redshift,
    }

    tokens = predictions_module.inputs(row)

    found = tokens.get(predictions_module.REDSHIFT_KEY)
    assert (None if found is None else found.tolist()) == (
        None if redshift is None else [redshift]
    )


def test_one_batched_decode_matches_decoding_each_block_of_slots_alone(
    random_weights: None,
) -> None:
    """Decoding all target blocks at once equals decoding each block alone."""
    aion = encode_module.model()
    row = {survey: [0] * TOKEN_COUNTS[survey] for survey in STORE_COLUMNS}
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
        states = torch.empty(len(positions), encoded.shape[-1])
        for start in range(0, len(positions), predictions_module.CHUNK):
            chosen = order[start : start + predictions_module.CHUNK]
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.float16):
                decoded = aion._decode(
                    encoded,
                    encoder_mask,
                    aion.mask_token.expand(1, len(chosen), -1),
                    embedding.pos_emb[:, torch.as_tensor(positions)[chosen]]
                    + embedding.mod_emb,
                    torch.zeros(1, len(chosen), len(chosen), dtype=torch.bool),
                )
            states[chosen] = decoded[0].float()
        with torch.inference_mode():
            alone = torch.log_softmax(embedding.forward_logits(states), dim=-1)
        np.testing.assert_allclose(batched[key], alone.numpy(), atol=2e-3)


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
