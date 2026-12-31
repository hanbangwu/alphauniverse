from collections.abc import Iterator

import numpy as np
import pytest
from aion.modalities import DESISpectrum, LegacySurveyImage

import alphauniverse
from alphauniverse import library
from alphauniverse.build import Build
from alphauniverse.config import (
    HSC_TABLE_COLUMNS,
    LS_BANDS,
    LS_TABLE_COLUMNS,
    MODALITY_MODES,
    MODES,
    REDSHIFT,
    TABLE_VALUE_COLUMNS,
    TEXT_MENUS,
    TOKEN_SURVEYS,
    WEMM_DIM,
)
from alphauniverse.encoding.artifacts import encode
from alphauniverse.search import pql, slot_level_search, whole_mode_search
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from alphauniverse.search.artifacts.whole_mode_index import generate_whole_mode_index
from alphauniverse.text_search.text_search import TextQuery, text_search
from tests.products import (
    COVERAGE,
    GALAXIES,
    fakes,
    identifiers,
    observed_galaxies,
    using,
    write_predictions,
    write_tokens,
)

QUERY = "galaxy-0"
MAP_SHAPES = {
    "ls_image": alphauniverse.IMAGE_TOKEN_GRID,
    "hsc_image": alphauniverse.IMAGE_TOKEN_GRID,
    "desi_spectrum": (alphauniverse.SPECTRUM_TOKENS,),
    "sdss_spectrum": (alphauniverse.SPECTRUM_TOKENS,),
    "ls_table": (len(alphauniverse.LS_TABLE_COLUMNS),),
    "hsc_table": (len(alphauniverse.HSC_TABLE_COLUMNS),),
    "desi_table": (1,),
    "sdss_table": (1,),
}


@pytest.fixture(scope="module", autouse=True)
def store(shallow: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        generate_whole_mode_index(products)
        rng = np.random.default_rng(0)
        products.text_index.save_master_menu(
            {
                f"{TEXT_MENUS}_centroids": rng.standard_normal((1, WEMM_DIM)).astype(
                    np.float16
                ),
                "query_mean": rng.standard_normal(WEMM_DIM).astype(np.float32),
            }
        )
        products.text_index.save_menus(
            TEXT_MENUS,
            [
                {
                    "galaxy": np.repeat(
                        np.arange(GALAXIES, dtype=np.int32), len(MODALITY_MODES)
                    ),
                    "modality": np.tile(
                        np.arange(len(MODALITY_MODES), dtype=np.int8), GALAXIES
                    ),
                    "vector": rng.standard_normal(
                        (GALAXIES * len(MODALITY_MODES), WEMM_DIM)
                    ).astype(np.float16),
                }
            ],
        )
        yield products


@pytest.mark.parametrize(
    "call",
    [
        lambda: alphauniverse.search_by_slot("unknown", ls_table=np.ones(12)),
        lambda: alphauniverse.search_by_slot(QUERY),
        lambda: alphauniverse.search_by_slot(QUERY, ls_image=np.zeros((24, 24))),
        lambda: alphauniverse.search_by_slot(QUERY, ls_image=np.ones(576)),
        lambda: alphauniverse.search_by_mode(QUERY, ()),
    ],
)
def test_an_unknown_galaxy_an_empty_selection_or_a_misshapen_mask_raises_value_error(
    call,
) -> None:
    """Bad public inputs raise ValueError, as the docstrings promise."""
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize("name", MAP_SHAPES)
def test_a_mask_selects_the_tokens_it_marks(name: str) -> None:
    """Each modality's mask selects its own tokens, in reading order over the image or by column name, and its maps, scores and positions come back under its public name."""
    shape = MAP_SHAPES[name]
    marked = {(24, 24): [(0, 17), (12, 3)], (272,): [(40,), (271,)]}.get(
        shape, [(shape[0] - 1,)]
    )
    mask = np.zeros(shape, bool)
    for place in marked:
        mask[place] = True
    if len(shape) == 2:
        selection = {name: (17, 291)}
    elif shape == (272,):
        selection = {name: (40, 271)}
    else:
        columns = (REDSHIFT, *TABLE_VALUE_COLUMNS)
        names = {
            "ls_table": alphauniverse.LS_TABLE_COLUMNS,
            "hsc_table": alphauniverse.HSC_TABLE_COLUMNS,
        }.get(name, (REDSHIFT,))
        bare = [column.partition("-")[0] for column in columns]
        selection = {"table_values": (bare.index(names[-1]),)}

    found = alphauniverse.search_by_slot(QUERY, **{name: mask})

    expected = slot_level_search.search(pql.Query(galaxy=0, **selection))
    assert found.galaxies == [f"galaxy-{galaxy}" for galaxy in expected.galaxies]
    np.testing.assert_array_equal(found.scores, expected.scores)
    assert found.modality_scores.keys() == {name}
    np.testing.assert_array_equal(found.modality_scores[name], expected.scores)
    assert found.maps.keys() == MAP_SHAPES.keys()
    for mode, size in MAP_SHAPES.items():
        assert found.maps[mode].shape == (len(found.galaxies), *size)
    if name in expected.maps:
        np.testing.assert_array_equal(
            found.maps[name].reshape(len(found.galaxies), -1), expected.maps[name]
        )
        np.testing.assert_array_equal(found.positions[name], expected.positions[name])
    else:
        assert not found.positions
        (slot,) = selection["table_values"]
        np.testing.assert_array_equal(
            found.maps[name][:, -1], expected.maps["table_values"][:, slot]
        )


def test_catalog_columns_are_named_in_the_order_they_are_searched() -> None:
    """The public column names, which index the catalog masks and maps, are the stored columns in order."""
    for public, stored in (
        (alphauniverse.LS_TABLE_COLUMNS, LS_TABLE_COLUMNS),
        (alphauniverse.HSC_TABLE_COLUMNS, HSC_TABLE_COLUMNS),
    ):
        assert public == tuple(column.partition("-")[0] for column in stored)


def test_an_image_token_is_at_its_row_and_column_of_the_grid() -> None:
    """Changing a real image inside one cell of the public token grid changes the tokens around that cell."""
    cell = observed_galaxies()[TOKEN_SURVEYS["ls"]][0].as_py()
    rows, columns = alphauniverse.IMAGE_TOKEN_GRID
    pixels = 96 // rows
    before = encode.image(LegacySurveyImage, cell, LS_BANDS).reshape(rows, columns)
    for row, column in ((3, 17), (20, 5)):
        flux = np.array(cell["flux"], np.float32)
        top, left = 32 + pixels * row, 32 + pixels * column
        flux[:, top : top + pixels, left : left + pixels] += 20

        after = encode.image(LegacySurveyImage, cell | {"flux": flux}, LS_BANDS)

        changed = np.argwhere((after.reshape(rows, columns) != before).cpu().numpy())
        np.testing.assert_allclose(np.median(changed, axis=0), (row, column), atol=1)


def test_a_spectrum_token_is_at_the_wavelength_its_index_gives() -> None:
    """Adding a feature in one public spectral window of a real spectrum changes tokens most densely around that window."""
    cell = observed_galaxies()[TOKEN_SURVEYS["desi"]][0].as_py()
    wavelength = np.array(cell["lambda"])
    before = encode.spectrum(DESISpectrum, cell)[0, 1:]
    assert len(before) == alphauniverse.SPECTRUM_TOKENS
    width = alphauniverse.SPECTRUM_TOKEN_WIDTH.to_value("AA")
    for token in (40, 130, 200):
        start = alphauniverse.SPECTRUM_START.to_value("AA") + token * width
        flux = np.array(cell["flux"])
        inside = (wavelength >= start) & (wavelength < start + width)
        flux[inside] += np.where(wavelength[inside] < start + width / 2, 30, -30)

        after = encode.spectrum(DESISpectrum, cell | {"flux": flux})[0, 1:]

        changed = (after != before).cpu().numpy()
        densest = np.convolve(changed, np.hanning(17), mode="same").argmax()
        np.testing.assert_allclose(densest, token, atol=2)


def test_both_spectroscopic_table_masks_select_the_redshift_token() -> None:
    """The desi_table and sdss_table masks both select AION's one redshift token."""
    desi = alphauniverse.search_by_slot(QUERY, desi_table=[True])
    sdss = alphauniverse.search_by_slot(QUERY, sdss_table=[True])

    assert desi.galaxies == sdss.galaxies
    np.testing.assert_array_equal(desi.scores, sdss.scores)
    np.testing.assert_array_equal(
        desi.modality_scores["desi_table"], sdss.modality_scores["sdss_table"]
    )


def test_a_whole_mode_search_reads_public_names_as_their_modes() -> None:
    """Public modality names search their internal modes, the redshift aliases included."""
    found = alphauniverse.search_by_mode(QUERY, ("ls_table", "sdss_table"))

    expected = whole_mode_search.search(
        pql.ModeQuery(galaxy=0, modes=frozenset({"ls_table", REDSHIFT}))
    )
    assert found.galaxies == [f"galaxy-{galaxy}" for galaxy in expected.galaxies]
    np.testing.assert_array_equal(found.scores, expected.scores)


@pytest.mark.parametrize(
    "search",
    [
        lambda: alphauniverse.search_by_slot(
            QUERY, hsc_image=np.ones((24, 24)), sdss_table=[True]
        ),
        lambda: alphauniverse.search_by_mode(QUERY, ("hsc_image", "sdss_table")),
    ],
)
def test_each_match_lists_the_selected_modes_it_lacks_by_public_name(search) -> None:
    """Predicted names exactly the selected modes each galaxy was never observed in, as the caller named them."""
    found = search()

    assert sorted(found.galaxies) == identifiers(GALAXIES)
    for name, predicted in zip(found.galaxies, found.predicted, strict=True):
        galaxy = identifiers(GALAXIES).index(name)
        assert predicted == [
            mode
            for mode, survey in (("hsc_image", "hsc"), ("sdss_table", REDSHIFT))
            if not COVERAGE[survey][galaxy]
        ]


@pytest.mark.parametrize(
    "search",
    [
        lambda **options: alphauniverse.search_by_slot(
            QUERY, hsc_image=np.ones((24, 24)), **options
        ),
        lambda **options: alphauniverse.search_by_mode(
            QUERY, ("hsc_image",), **options
        ),
    ],
)
def test_the_caller_chooses_how_many_matches_and_whether_all_were_observed(
    search,
) -> None:
    """Asked for observed galaxies only, or for fewer matches, both searches give just those after the query."""
    observed = [
        name for name, seen in zip(identifiers(GALAXIES), COVERAGE["hsc"]) if seen
    ]

    assert sorted(search(observed_only=True).galaxies) == observed
    assert search(matches=2).galaxies == search().galaxies[:3]


def test_a_text_search_gives_every_mode_s_score_by_public_name(
    store: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text search results carry each internal mode's score under its public name."""
    query = np.random.default_rng(1).standard_normal(WEMM_DIM).astype(np.float32)
    monkeypatch.setattr(library, "embed_query", lambda _: query)

    found = alphauniverse.search_by_text("a red galaxy", matches=4)

    direct = text_search(
        TextQuery(text="a red galaxy", matches=4), lambda _: query, store.text_index
    )
    assert found.galaxies == [f"galaxy-{galaxy}" for galaxy in direct.galaxies.tolist()]
    assert found.modality_scores.keys() == MAP_SHAPES.keys()
    for name, mode in (
        ("ls_image", "ls_image"),
        ("sdss_spectrum", "sdss_spectrum"),
        ("desi_table", REDSHIFT),
        ("sdss_table", REDSHIFT),
        ("hsc_table", "hsc_table"),
    ):
        np.testing.assert_array_equal(
            found.modality_scores[name], direct.modes[:, MODES.index(mode)]
        )
