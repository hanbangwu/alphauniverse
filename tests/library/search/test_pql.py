from collections.abc import Iterator
from itertools import accumulate

import numpy as np
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage

from alphauniverse.config import (
    IMAGE_MODES,
    KEPT,
    MODES,
    OBSERVATIONS,
    PROBABILITY_FLOOR,
    REDSHIFT,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_FLOOR,
    TABLE_MODES,
    TOP_CODES,
    WIDTHS,
)
from alphauniverse.predictions import store as predictions_store
from alphauniverse.predictions.build.embeddings import generate_token_embeddings
from alphauniverse.predictions.build.grams import generate_token_grams
from alphauniverse.search import pql
from tests.products import (
    COVERAGE,
    GALAXIES,
    ArrayRows,
    Fakes,
    fakes,
    random_predicted,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0
SELECTION = {
    "ls_image": (0, 17, 300, 575),
    "hsc_image": (5, 6, 7),
    "desi_spectrum": (40, 41, 42),
    "sdss_spectrum": (100,),
    "table_values": (0, 2, 6, 15),
}
SELECTED = {
    "ls_image": [0, 17, 300, 575],
    "hsc_image": [5, 6, 7],
    "desi_spectrum": [40, 41, 42],
    "sdss_spectrum": [100],
    REDSHIFT: [0],
    "ls_table": [1, 5],
    "hsc_table": [2],
}
OFFSETS = dict(zip(MODES, accumulate((0, *WIDTHS.values()))))


@pytest.fixture(scope="module")
def store() -> Iterator[Fakes]:
    with using(fakes()) as products:
        write_tokens()
        write_predictions(GALAXIES)
        yield products


@pytest.fixture(scope="module")
def stored(store: Fakes) -> ArrayRows:
    return store.predictions.take(np.arange(GALAXIES))


@pytest.fixture(scope="module")
def whole_modes(store: Fakes) -> None:
    generate_token_grams()
    generate_token_embeddings()


def dense(rows: ArrayRows, mode: str, kept: int) -> np.ndarray:
    if mode in IMAGE_MODES:
        survey = IMAGE_MODES[mode]
        vocabulary = MODALITY_INFO["tok_image"]["vocab_size"]
        codes = np.concatenate(
            [rows.image_codes(survey), rows.image_query_codes(survey)], axis=-1
        ).astype(np.int64)
        probabilities = np.concatenate(
            [rows.image_probabilities(survey), rows.image_query_probabilities(survey)],
            axis=-1,
        ).astype(np.float64)
        rest = (rows.image_rest if kept == KEPT else rows.image_tails)(survey)
        found = np.repeat(
            (rest.astype(np.float64) / (vocabulary - kept))[..., None],
            vocabulary,
            axis=-1,
        )
        np.put_along_axis(found, codes[..., :kept], probabilities[..., :kept], axis=-1)
        return found
    if mode in SPECTRUM_MODES:
        survey = SPECTRUM_MODES[mode]
        mean, directions = predictions_store.PREDICTIONS_STORE.basis(survey)
        coefficients = (
            rows.spectrum_offsets(survey).astype(np.float64)[..., None]
            + rows.spectrum_coefficients(survey).astype(np.float64)
            * rows.spectrum_steps(survey).astype(np.float64)[..., None]
        )
        return mean + coefficients @ directions
    return rows.table_values(mode).astype(np.float64)


def own(rows: ArrayRows, mode: str, galaxy: int) -> np.ndarray:
    return dense(rows.slice(galaxy, 1), mode, TOP_CODES)[0]


def floored(mode: str, overlaps: np.ndarray) -> np.ndarray:
    if mode in SPECTRUM_MODES:
        return np.maximum(overlaps, SPECTRUM_TOKEN_FLOOR)
    return overlaps


def slot_agreements(rows: ArrayRows, mode: str, galaxy: int) -> np.ndarray:
    overlaps = (dense(rows, mode, KEPT) * own(rows, mode, galaxy)).sum(axis=-1)
    return np.log(np.maximum(floored(mode, overlaps), PROBABILITY_FLOOR))


def best_overlaps(rows: ArrayRows, mode: str, galaxy: int, slots: list) -> np.ndarray:
    return floored(mode, dense(rows, mode, KEPT) @ own(rows, mode, galaxy)[slots].T)


def best_agreements(rows: ArrayRows, mode: str, galaxy: int, slots: list) -> np.ndarray:
    found = best_overlaps(rows, mode, galaxy, slots).max(axis=1)
    return np.log(np.maximum(found, PROBABILITY_FLOOR))


def peaks(rows: ArrayRows, mode: str, galaxy: int) -> np.ndarray:
    return np.log(own(rows, mode, galaxy).max(axis=-1))


def standardized(sums: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean(
        [(values - values.mean()) / values.std() for values in sums.values()], axis=0
    )


def ranking(expected: np.ndarray, galaxy: int) -> list[int]:
    others = np.delete(np.arange(len(expected)), galaxy)
    return [galaxy, *others[np.argsort(-expected[others], kind="stable")].tolist()]


def test_matches_rank_by_the_mean_standardized_log_overlap_sum_of_each_selected_mode(
    stored: ArrayRows,
) -> None:
    """Patch search scores and ranks by the mean standardized log-overlap sum over modes."""
    found = pql.search(pql.Query(galaxy=GALAXY, **SELECTION, matches=GALAXIES - 1))

    sums = {
        mode: slot_agreements(stored, mode, GALAXY)[:, slots].sum(axis=1)
        for mode, slots in SELECTED.items()
    }
    expected = standardized(sums)
    assert found.galaxies.tolist() == ranking(expected, GALAXY)
    np.testing.assert_allclose(found.scores, expected[found.galaxies], atol=4e-6)
    for mode, values in sums.items():
        np.testing.assert_allclose(
            found.sums[mode], values[found.galaxies], rtol=2e-6, err_msg=mode
        )


def test_maps_compare_every_slot_with_the_same_slot_of_the_query_relative_to_its_peak(
    stored: ArrayRows,
) -> None:
    """Maps give every slot's overlap with the query's same slot, relative to the query's peak."""
    found = pql.search(pql.Query(galaxy=GALAXY, **SELECTION, matches=3))

    expected = {
        mode: np.exp(
            slot_agreements(stored, mode, GALAXY) - peaks(stored, mode, GALAXY)
        )[found.galaxies]
        for mode in MODES
    }
    assert found.maps.keys() == {*IMAGE_MODES, *SPECTRUM_MODES, "table_values"}
    for mode in (*IMAGE_MODES, *SPECTRUM_MODES):
        np.testing.assert_allclose(
            found.maps[mode], expected[mode], rtol=2e-6, atol=1e-6
        )
    np.testing.assert_allclose(
        found.maps["table_values"],
        np.hstack([expected[mode] for mode in TABLE_MODES]),
        rtol=2e-6,
        atol=1e-6,
    )


def test_a_position_independent_mode_matches_each_selected_slot_at_its_best_slot(
    stored: ArrayRows,
) -> None:
    """Anywhere matching scores, maps and positions each selected slot at the other galaxy's best slot."""
    selected = {"ls_image": [0, 17, 300], "desi_spectrum": [40, 41, 42]}
    query = pql.Query(
        galaxy=GALAXY,
        **{mode: tuple(slots) for mode, slots in selected.items()},
        anywhere=tuple(selected),
        matches=GALAXIES - 1,
    )

    found = pql.search(query)

    sums = {
        mode: best_agreements(stored, mode, GALAXY, slots).sum(axis=1)
        for mode, slots in selected.items()
    }
    assert found.galaxies.tolist() == ranking(standardized(sums), GALAXY)
    for mode, slots in selected.items():
        np.testing.assert_allclose(
            found.sums[mode], sums[mode][found.galaxies], rtol=2e-6, err_msg=mode
        )
        overlaps = best_overlaps(stored, mode, GALAXY, slots)[found.galaxies]
        np.testing.assert_allclose(
            found.maps[mode],
            (overlaps / own(stored, mode, GALAXY)[slots].max(axis=-1)).max(axis=-1),
            rtol=2e-6,
            atol=1e-6,
            err_msg=mode,
        )
        np.testing.assert_array_equal(found.positions[mode], overlaps.argmax(axis=1))


def test_one_mode_similarity_is_the_mean_overlap_fraction_of_the_query_s_peak(
    stored: ArrayRows,
) -> None:
    """Similarity is the geometric mean, over selected slots, of overlap relative to the query's peak."""
    found = pql.search(pql.Query(galaxy=GALAXY, table_values=(2, 6), matches=3))

    fractions = (
        slot_agreements(stored, "ls_table", GALAXY) - peaks(stored, "ls_table", GALAXY)
    )[:, [1, 5]]
    np.testing.assert_allclose(
        found.similarity, np.exp(fractions.mean(axis=1))[found.galaxies], rtol=1e-6
    )


def test_with_certain_codes_matches_rank_by_how_many_selected_tokens_agree(
    products: Fakes,
) -> None:
    """With certain codes, a match's score counts its disagreeing tokens at the float32 floor."""
    agreeing = [4, 2, 0, 4, 1, 3]
    slots = np.arange(LegacySurveyImage.num_tokens)

    def certain(galaxy: int) -> dict[str, np.ndarray]:
        found = random_predicted(galaxy)
        codes = np.where(slots < agreeing[galaxy], slots, slots + 1)
        logits = np.full_like(found["tok_image"], -1e4)
        logits[slots, codes] = 0
        return found | {"tok_image": logits}

    write_tokens()
    write_predictions(GALAXIES, certain)

    found = pql.search(pql.Query(galaxy=0, ls_image=(0, 1, 2, 3), matches=5))

    assert found.galaxies.tolist() == [0, 3, 5, 1, 4, 2]
    np.testing.assert_allclose(
        found.scores,
        (4 - np.array(agreeing)[found.galaxies]) * np.log(PROBABILITY_FLOOR),
        rtol=1e-6,
    )


def test_predicted_lists_the_selected_observations_each_galaxy_lacks(
    store: Fakes,
) -> None:
    """Results list, per galaxy, the selected observations it lacks, the query included."""
    found = pql.search(
        pql.Query(galaxy=1, hsc_image=(0,), table_values=(0,), matches=5)
    )

    assert found.galaxies[0] == 1
    assert found.predicted == [
        [
            survey
            for survey in OBSERVATIONS
            if survey in {"hsc", REDSHIFT} and not COVERAGE[survey][galaxy]
        ]
        for galaxy in found.galaxies.tolist()
    ]


def test_observed_only_drops_galaxies_lacking_a_selected_observation(
    store: Fakes,
) -> None:
    """observed_only keeps only galaxies with every selected observation."""
    found = pql.search(
        pql.Query(galaxy=1, hsc_image=(0,), observed_only=True, matches=5)
    )

    assert found.galaxies[0] == 1
    assert sorted(found.galaxies[1:].tolist()) == [
        galaxy for galaxy, present in enumerate(COVERAGE["hsc"]) if present
    ]


def agreement_values(rows: ArrayRows, galaxy: int) -> np.ndarray:
    return np.concatenate(
        [slot_agreements(rows, mode, galaxy) for mode in MODES], axis=1
    )


def selected_columns(selected: dict[str, list[int]]) -> np.ndarray:
    return np.concatenate(
        [OFFSETS[mode] + np.array(slots) for mode, slots in selected.items()]
    )


def partial_correlations(values: np.ndarray, chosen: np.ndarray) -> np.ndarray:
    score = values[:, chosen].sum(axis=1)
    control = (values.sum(axis=1) - score) / (values.shape[1] - len(chosen))
    design = np.c_[np.ones(len(values)), control]

    def residual(target: np.ndarray) -> np.ndarray:
        return target - design @ np.linalg.lstsq(design, target)[0]

    return np.array(
        [
            np.corrcoef(residual(score), residual(values[:, index]))[0, 1]
            if np.ptp(values[:, index])
            else 0
            for index in range(values.shape[1])
        ]
    )


def test_saliency_is_each_slot_s_partial_correlation_with_the_score_over_other_galaxies(
    stored: ArrayRows,
) -> None:
    """Saliency is each slot's partial correlation with the score over other galaxies, and 0 where a slot never varies."""
    values = np.delete(agreement_values(stored, GALAXY), GALAXY, axis=0)

    found = pql.saliency(pql.Selection(galaxy=GALAXY, **SELECTION))

    np.testing.assert_allclose(
        found, partial_correlations(values, selected_columns(SELECTED)), atol=2e-4
    )


def test_position_independent_saliency_uses_each_slot_s_best_overlap(
    stored: ArrayRows,
) -> None:
    """Anywhere saliency correlates over each slot's best overlap on the other galaxies."""
    values = agreement_values(stored, GALAXY)
    start = OFFSETS["ls_image"]
    values[:, start : start + LegacySurveyImage.num_tokens] = best_agreements(
        stored, "ls_image", GALAXY, list(range(LegacySurveyImage.num_tokens))
    )

    found = pql.saliency(
        pql.Selection(galaxy=GALAXY, **SELECTION, anywhere=("ls_image",))
    )

    expected = partial_correlations(
        np.delete(values, GALAXY, axis=0), selected_columns(SELECTED)
    )
    np.testing.assert_allclose(found, expected, atol=2e-4)


def test_at_full_rank_a_whole_mode_search_scores_as_a_search_selecting_every_token(
    stored: ArrayRows, whole_modes: None
) -> None:
    """At full rank, whole-mode search ranks and scores as patch search with every token selected."""
    modes = {"desi_spectrum", "ls_table", REDSHIFT}
    query = pql.ModeQuery(
        galaxy=GALAXY, modes=modes, anywhere={"desi_spectrum"}, matches=GALAXIES - 1
    )

    found = pql.mode_search(query)

    expected = standardized(
        {
            "desi_spectrum": best_agreements(
                stored, "desi_spectrum", GALAXY, list(range(WIDTHS["desi_spectrum"]))
            ).sum(axis=1),
            "ls_table": slot_agreements(stored, "ls_table", GALAXY).sum(axis=1),
            REDSHIFT: slot_agreements(stored, REDSHIFT, GALAXY).sum(axis=1),
        }
    )
    assert found.galaxies.tolist() == ranking(expected, GALAXY)
    np.testing.assert_allclose(found.scores, expected[found.galaxies], atol=4e-6)
    np.testing.assert_allclose(sum(found.contributions.values()), found.scores)
    assert found.predicted == [
        [
            survey
            for survey in OBSERVATIONS
            if survey in {"ls", "desi", REDSHIFT} and not COVERAGE[survey][galaxy]
        ]
        for galaxy in found.galaxies.tolist()
    ]
