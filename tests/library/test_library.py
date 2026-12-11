from collections.abc import Iterator

import astropy.units as u
import numpy as np
import pyarrow as pa
import pytest

import alphauniverse
from alphauniverse import library
from alphauniverse.build import Build
from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    HSC_BANDS,
    LS_BANDS,
    MODALITY_MODES,
    MODES,
    REDSHIFT,
    TEXT_MENUS,
    WEMM_DIM,
)
from alphauniverse.search import pql, slot_level_search, whole_mode_search
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from alphauniverse.search.artifacts.whole_mode_index import generate_whole_mode_index
from alphauniverse.text_search.text_search import TextQuery, text_search
from tests.products import (
    GALAXIES,
    fakes,
    identifiers,
    using,
    write_predictions,
    write_tokens,
)

QUERY = "galaxy-0"
SHAPES = {
    "ls_image": (len(LS_BANDS), 96, 96),
    "hsc_image": (len(HSC_BANDS), 96, 96),
    "desi_spectrum": (len(AION_SPECTRUM_GRID),),
    "sdss_spectrum": (len(AION_SPECTRUM_GRID),),
    REDSHIFT: (1,),
    "ls_table": (len(alphauniverse.LS_TABLE_COLUMNS),),
    "hsc_table": (len(alphauniverse.HSC_TABLE_COLUMNS),),
}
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
def store(random_weights: None) -> Iterator[Build]:
    with using(fakes()) as products:
        write_tokens(products.tokens)
        write_predictions(products.predictions, GALAXIES)
        generate_slot_index(products)
        generate_whole_mode_index(products)
        rng = np.random.default_rng(0)
        ids = pa.array(identifiers(GALAXIES))
        with products.aion_predictions.writer() as writer:
            writer.write(
                ids,
                {
                    mode: np.broadcast_to(
                        np.arange(GALAXIES, dtype=np.float32).reshape(
                            -1, *[1] * len(shape)
                        ),
                        (GALAXIES, *shape),
                    )
                    for mode, shape in SHAPES.items()
                },
            )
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


def test_each_prediction_is_the_named_galaxy_s_in_the_documented_shape() -> None:
    """Predictions return the named galaxy's row, in the documented shape, grid and columns."""
    image = alphauniverse.predict_image("galaxy-3", "hsc")
    spectrum = alphauniverse.predict_spectrum("galaxy-3", "sdss")
    table = alphauniverse.predict_tabular("galaxy-3", "ls")

    assert image.shape == SHAPES["hsc_image"]
    assert (image == 3).all()
    assert spectrum["wavelength"].unit == u.AA
    np.testing.assert_array_equal(spectrum["wavelength"].value, AION_SPECTRUM_GRID)
    assert (spectrum["flux"] == 3).all()
    assert table.colnames == list(alphauniverse.LS_TABLE_COLUMNS)
    assert len(table) == 1
    assert all(table[name][0] == 3 for name in table.colnames)


@pytest.mark.parametrize(
    "call",
    [
        lambda: alphauniverse.predict_image("unknown", "ls"),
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


def test_masks_select_the_tokens_they_mark() -> None:
    """Public masks select the tokens they mark, and maps come back split by public mode."""
    image = np.zeros(alphauniverse.IMAGE_TOKEN_GRID, bool)
    image[0, 17] = image[12, 12] = True
    table = np.zeros(len(alphauniverse.LS_TABLE_COLUMNS), bool)
    table[[1, 5]] = True

    found = alphauniverse.search_by_slot(QUERY, ls_image=image, ls_table=table)

    expected = slot_level_search.search(
        pql.Query(galaxy=0, ls_image=(17, 300), table_values=(2, 6))
    )
    assert found.galaxies == [f"galaxy-{galaxy}" for galaxy in expected.galaxies]
    np.testing.assert_array_equal(found.scores, expected.scores)
    assert found.modality_scores.keys() == {"ls_image", "ls_table"}
    np.testing.assert_array_equal(
        found.modality_scores["ls_table"], expected.sums["ls_table"]
    )
    np.testing.assert_array_equal(
        found.maps["hsc_image"], expected.maps["hsc_image"].reshape(-1, 24, 24)
    )
    for name, columns in (
        ("desi_table", slice(0, 1)),
        ("ls_table", slice(1, 13)),
        ("hsc_table", slice(13, 26)),
    ):
        np.testing.assert_array_equal(
            found.maps[name], expected.maps["table_values"][:, columns]
        )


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
