from collections.abc import Iterator
from itertools import accumulate

import numpy as np
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage

from alphauniverse import data
from alphauniverse.build import Build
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
from alphauniverse.search import pql
from tests.products import (
    COVERAGE,
    GALAXIES,
    ArrayRows,
    fakes,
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
def store() -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        yield products


@pytest.fixture(scope="module")
def stored(store: Build) -> ArrayRows:
    return store.predictions.take(np.arange(GALAXIES))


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
        mean, directions = data.data().predictions.basis(survey)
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


def test_maps_compare_every_slot_with_the_same_slot_of_the_query_relative_to_its_peak(
    stored: ArrayRows,
) -> None:
    """Maps give every slot's overlap with the query's same slot, relative to the query's peak."""
    forms = pql.galaxy_forms(GALAXY)

    found = pql.maps(forms, pql.slot_peaks(forms), stored)

    expected = {
        mode: np.exp(
            slot_agreements(stored, mode, GALAXY) - peaks(stored, mode, GALAXY)
        )
        for mode in MODES
    }
    assert found.keys() == {*IMAGE_MODES, *SPECTRUM_MODES, "table_values"}
    for mode in (*IMAGE_MODES, *SPECTRUM_MODES):
        np.testing.assert_allclose(found[mode], expected[mode], rtol=2e-6, atol=1e-6)
    np.testing.assert_allclose(
        found["table_values"],
        np.hstack([expected[mode] for mode in TABLE_MODES]),
        rtol=2e-6,
        atol=1e-6,
    )


def test_basket_maps_show_each_slot_s_best_overlap_with_a_selected_slot(
    stored: ArrayRows,
) -> None:
    """Basket maps give each slot's best overlap with any selected slot relative to that slot's peak, and each selected slot's best position."""
    selected = {"ls_image": [0, 17, 300], "desi_spectrum": [40, 41, 42]}
    chosen = {mode: np.array(slots) for mode, slots in selected.items()}
    peaks_found = pql.slot_peaks(pql.galaxy_forms(GALAXY))

    shown, positions = pql.basket_maps(
        GALAXY, stored, chosen, pql.selected_peaks(peaks_found, chosen)
    )

    for mode, slots in selected.items():
        overlaps = best_overlaps(stored, mode, GALAXY, slots)
        np.testing.assert_allclose(
            shown[mode],
            (overlaps / own(stored, mode, GALAXY)[slots].max(axis=-1)).max(axis=-1),
            rtol=2e-6,
            atol=1e-6,
            err_msg=mode,
        )
        np.testing.assert_array_equal(positions[mode], overlaps.argmax(axis=1))


def test_predicted_lists_the_needed_observations_each_galaxy_lacks(
    store: Build,
) -> None:
    """Predicted lists, per galaxy, the observations its modes need that it lacks."""
    galaxies = np.arange(GALAXIES)

    found = pql.predicted({"hsc_image", "desi_spectrum"}, galaxies)

    assert found == [
        [
            survey
            for survey in OBSERVATIONS
            if survey in {"hsc", "desi"} and not COVERAGE[survey][galaxy]
        ]
        for galaxy in galaxies.tolist()
    ]


def test_ranked_puts_the_query_first_and_drops_galaxies_lacking_a_required_observation(
    store: Build,
) -> None:
    """Ranking puts the query first, then the others by descending score, keeping only those observed in every required survey."""
    scored = np.arange(GALAXIES, dtype=np.float32)

    found = pql.ranked(scored, 1, GALAXIES, ("hsc_image",))

    assert found.tolist() == [
        1,
        *[
            galaxy
            for galaxy in range(GALAXIES - 1, -1, -1)
            if galaxy != 1 and COVERAGE["hsc"][galaxy]
        ],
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
