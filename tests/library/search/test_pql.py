from collections.abc import Callable, Iterator

import numpy as np
import pytest

from alphauniverse import data
from alphauniverse.build import Build
from alphauniverse.config import (
    IMAGE_MODES,
    KEPT,
    MODES,
    OBSERVATIONS,
    PROBABILITY_FLOOR,
    QUERY_COLUMNS,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_FLOOR,
    TABLE_MODES,
    TOP_CODES,
    every_mode,
)
from alphauniverse.search import pql
from tests.products import (
    COVERAGE,
    GALAXIES,
    ArrayRows,
    dense,
    fakes,
    using,
    write_predictions,
    write_tokens,
)

GALAXY = 0


@pytest.fixture(scope="module")
def store() -> Iterator[Build]:
    with using(fakes()) as products, pytest.MonkeyPatch.context() as patch:
        patch.setattr(pql, "BLOCK", 100 * GALAXIES)
        patch.setattr(pql, "CHUNK", 4)
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        yield products


@pytest.fixture(scope="module")
def stored(store: Build) -> ArrayRows:
    return store.predictions.take(np.arange(GALAXIES), every_mode(QUERY_COLUMNS))


def own(rows: ArrayRows, mode: str, galaxy: int) -> np.ndarray:
    return dense(rows.slice(galaxy, 1), data.data().predictions, mode, TOP_CODES)[0]


def floored(mode: str, overlaps: np.ndarray) -> np.ndarray:
    if mode in SPECTRUM_MODES:
        return np.maximum(overlaps, SPECTRUM_TOKEN_FLOOR)
    return overlaps


def slot_agreements(rows: ArrayRows, mode: str, galaxy: int) -> np.ndarray:
    overlaps = (
        dense(rows, data.data().predictions, mode, KEPT) * own(rows, mode, galaxy)
    ).sum(axis=-1)
    return np.log(np.maximum(floored(mode, overlaps), PROBABILITY_FLOOR))


def best_overlaps(rows: ArrayRows, mode: str, galaxy: int, slots: list) -> np.ndarray:
    return floored(
        mode,
        dense(rows, data.data().predictions, mode, KEPT)
        @ own(rows, mode, galaxy)[slots].T,
    )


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
    selected = {
        "ls_image": [0, 17, 300],
        "hsc_image": [575],
        "desi_spectrum": [40, 41, 42],
        "sdss_spectrum": [0, 271],
    }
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
    """Ranking puts the query first, whatever it lacks, then the others by descending score, keeping only those observed in every required survey."""
    scored = np.arange(GALAXIES, dtype=np.float32)

    found = pql.ranked(scored, 1, GALAXIES, ("hsc_image", "desi_spectrum"))

    assert found.tolist() == [
        1,
        *[
            galaxy
            for galaxy in range(GALAXIES - 1, -1, -1)
            if galaxy != 1 and COVERAGE["hsc"][galaxy] and COVERAGE["desi"][galaxy]
        ],
    ]


def test_ranked_gives_the_best_matches_asked_for_besides_the_query(
    store: Build,
) -> None:
    """The query does not count toward the matches asked for, whether or not it scores among them."""
    scored = np.arange(GALAXIES, dtype=np.float32)

    assert pql.ranked(scored, 4, 2, ()).tolist() == [4, 5, 3]
    assert pql.ranked(scored, 0, 2, ()).tolist() == [0, 5, 4]


@pytest.mark.parametrize(
    "query",
    [
        lambda: pql.Query(galaxy=GALAXIES, ls_image=(0,)),
        lambda: pql.Query(galaxy=0),
        lambda: pql.Query(galaxy=0, ls_image=(576,)),
        lambda: pql.Query(galaxy=0, sdss_spectrum=(272,)),
        lambda: pql.Query(galaxy=0, table_values=(26,)),
        lambda: pql.Query(galaxy=0, ls_image=(0,), matches=129),
        lambda: pql.ModeQuery(galaxy=GALAXIES, modes=frozenset({"ls_image"})),
        lambda: pql.ModeQuery(galaxy=0, modes=frozenset()),
    ],
)
def test_a_query_for_a_galaxy_or_slot_that_does_not_exist_is_rejected(
    store: Build, query: Callable[[], object]
) -> None:
    """A query is valid only for a stored galaxy, slots its modes have and at least one of them."""
    with pytest.raises(ValueError):
        query()
