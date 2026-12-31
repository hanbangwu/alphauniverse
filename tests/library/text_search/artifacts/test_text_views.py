from collections import Counter
from concurrent.futures import Executor, Future
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import PIL.Image
import pyarrow as pa
import pytest

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    DATASET_DESI_SUFFIX,
    DATASET_HSC_SUFFIX,
    DATASET_LS_SUFFIX,
    QUERY_COLUMNS,
    TOKEN_SURVEYS,
    VIEW_TYPES,
    artifact,
    tensor,
)
from alphauniverse.encoding.store import rows
from alphauniverse.source import image, predicted_image, samples
from alphauniverse.text_search.artifacts import text_views
from tests.conftest import view_embedding
from tests.products import (
    COVERAGE,
    observed_source,
    write_predictions,
    write_tokens,
)


def parts(build: Build) -> pa.Table:
    return pa.concat_tables(build.text_views.views())


def test_text_view_parts_hold_no_held_out_galaxy(
    viewed: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every part's views belong to training galaxies only."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 12)

    text_views.generate_text_views(viewed)

    owners = rows(viewed.tokens, parts(viewed).column("object_id"))
    assert not np.isin(owners, text_views.held_out(viewed)).any()


def test_every_part_draws_its_own_views_each_stored_with_its_own_embedding(
    viewed: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parts are different draws, and each view's embedding is that of its own type and galaxy, though a part embeds its views type by type."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 120)
    monkeypatch.setattr(text_views, "VIEWS_PER_PART", 60)

    text_views.generate_text_views(viewed)

    first, second = (
        list(zip(part["object_id"].to_pylist(), part["view_type"].to_pylist()))
        for part in viewed.text_views.views()
    )
    assert len(first) == len(second) == 60
    assert first != second
    for table in (parts(viewed), viewed.text_views.held_out()):
        owners = rows(viewed.tokens, table.column("object_id")).tolist()
        types = [VIEW_TYPES[kind] for kind in table.column("view_type").to_pylist()]
        np.testing.assert_allclose(
            tensor(table.column("embedding")),
            [
                view_embedding(*view_type, galaxy)
                for view_type, galaxy in zip(types, owners, strict=True)
            ],
            atol=1e-3,
        )


def test_views_interrupted_between_parts_do_not_exist(
    viewed: Build, root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a part fails, the parts written before it are not left under the table's name."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 12)
    part = text_views.part

    def failing(build, index, *arguments):
        if index == 1:
            raise RuntimeError("interrupted")
        return part(build, index, *arguments)

    monkeypatch.setattr(text_views, "part", failing)

    with pytest.raises(RuntimeError, match="interrupted"):
        text_views.generate_text_views(
            replace(viewed, text_views=text_views.TextViewFiles(root))
        )

    assert not Path(artifact(root, "text_views")).exists()


def test_held_out_views_are_every_view_type_each_chosen_held_out_galaxy_has(
    viewed: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Held-out views cover every available view type of held-out galaxies only."""
    monkeypatch.setattr(text_views, "TEXT_VIEW_COUNT", 0)

    text_views.generate_text_views(viewed)

    found = viewed.text_views.held_out()
    owners = rows(viewed.tokens, found.column("object_id"))
    galaxies = np.unique(owners)
    available = text_views.weights(viewed, galaxies) > 0
    pairs = zip(owners.tolist(), found.column("view_type").to_pylist())
    assert len(galaxies) == 2
    assert np.isin(galaxies, text_views.held_out(viewed)).all()
    assert sorted(pairs) == [
        (galaxy, kind)
        for galaxy, row in zip(galaxies.tolist(), available)
        for kind in np.flatnonzero(row).tolist()
    ]


def test_an_observed_catalog_column_without_a_value_has_no_observed_view(
    viewed: Build,
) -> None:
    """A galaxy observed by a survey gets no observed view of a catalog column it has no value for, and keeps the others."""
    found = text_views.weights(viewed, np.array([0, 2]))

    missing = VIEW_TYPES.index(("observed", "tok_a_y"))
    present = VIEW_TYPES.index(("observed", "tok_a_z"))
    np.testing.assert_array_equal(found[:, missing], [0, 1])
    np.testing.assert_array_equal(found[:, present], [1, 1])


class Serial(Executor):
    """Runs each task as it is submitted."""

    def submit(self, task, /, *arguments, **options) -> Future:
        done = Future()
        done.set_result(task(*arguments, **options))
        return done


@pytest.fixture
def real(products: Build) -> Build:
    """A build of three real galaxies, whose AION predictions and predicted
    distributions of a catalog value tell the galaxies apart."""
    write_tokens(products.tokens, dict.fromkeys(COVERAGE, [True] * 3))
    write_predictions(products.predictions, 3)
    with products.aion_predictions.writer() as writer:
        rng = np.random.default_rng(0)
        writer.write(
            products.tokens.object_ids(),
            {
                "ls_image": rng.random((3, 4, 96, 96)),
                "hsc_image": 30 * rng.random((3, 5, 96, 96)),
                "desi_spectrum": rng.random((3, len(AION_SPECTRUM_GRID))),
                "sdss_spectrum": rng.random((3, len(AION_SPECTRUM_GRID))),
                "ls_table": 100 * rng.random((3, 12)),
                "hsc_table": 100 * rng.random((3, 13)),
                "redshift": rng.random((3, 1)),
            },
        )
    return replace(products, source=observed_source([()] * 3))


GALAXIES = np.array([2, 0])


@pytest.mark.parametrize("survey", ["ls", "hsc"])
@pytest.mark.parametrize("kind", ["observed", "aion_prediction"])
def test_an_image_view_is_the_galaxy_s_own_color_image_turned_or_mirrored(
    real: Build, kind: str, survey: str
) -> None:
    """Each image view is its galaxy's observed or predicted color image in one of its 8 orientations."""
    modality = {"ls": "tok_image", "hsc": "tok_image_hsc"}[survey]
    if kind == "observed":
        expected = [image(real.source, galaxy, survey) for galaxy in GALAXIES.tolist()]
    else:
        flux = real.aion_predictions.prediction(f"{survey}_image", GALAXIES)
        expected = [predicted_image(found, survey) for found in flux]

    views = text_views.documents(
        real, (kind, modality), GALAXIES, np.random.default_rng(0), Serial()
    )

    for view, encoded in zip(views, expected, strict=True):
        picture = np.asarray(PIL.Image.open(BytesIO(encoded)))
        turned = [
            np.rot90(mirrored, turns)
            for mirrored in (picture, picture[:, ::-1])
            for turns in range(4)
        ]
        assert any(np.array_equal(np.asarray(view), found) for found in turned)


def test_an_image_is_turned_every_way_and_left_alone_equally_often() -> None:
    """Augmenting gives all 8 orientations of an image, the image itself included, alike."""
    picture = PIL.Image.fromarray(np.arange(12, dtype=np.uint8).reshape(3, 4))
    rng = np.random.default_rng(0)

    found = Counter(
        (turned.size, turned.tobytes())
        for turned in (text_views.augmented(picture, rng) for _ in range(4000))
    )

    assert len(found) == 8
    assert (picture.size, picture.tobytes()) in found
    assert min(found.values()) > 400


@pytest.mark.parametrize("survey", ["desi", "sdss"])
@pytest.mark.parametrize("kind", ["observed", "aion_prediction"])
def test_a_spectrum_view_plots_the_galaxy_s_own_spectrum_over_its_survey(
    real: Build, kind: str, survey: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each spectrum view plots its galaxy's observed or predicted flux against its wavelengths, as its survey's."""
    monkeypatch.setattr(text_views, "plotted", lambda *arguments: arguments)

    views = text_views.documents(
        real,
        (kind, f"tok_spectrum_{survey}"),
        GALAXIES,
        np.random.default_rng(0),
        Serial(),
    )

    for (wavelength, flux, named, sigma), galaxy in zip(views, GALAXIES, strict=True):
        if kind == "observed":
            cell = real.source.data.column(TOKEN_SURVEYS[survey])[int(galaxy)]
            expected = samples(cell).values()
        else:
            predicted = real.aion_predictions.prediction(f"{survey}_spectrum", [galaxy])
            expected = AION_SPECTRUM_GRID, predicted[0]
        for found, values in zip((wavelength, flux), expected, strict=True):
            np.testing.assert_array_equal(found, values)
        assert named == survey
        assert sigma in (1, 2, 3)


@pytest.mark.parametrize("kind", ["observed", "aion_prediction"])
@pytest.mark.parametrize(
    ("modality", "mode", "index", "column", "name"),
    [
        ("tok_flux_r", "ls_table", 2, f"FLUX_R{DATASET_LS_SUFFIX}", "FLUX_R"),
        (
            "tok_mag_y",
            "hsc_table",
            9,
            f"y_cmodel_mag{DATASET_HSC_SUFFIX}",
            "y_cmodel_mag",
        ),
        ("tok_z", "redshift", 0, f"Z{DATASET_DESI_SUFFIX}", "redshift"),
    ],
)
def test_a_catalog_view_names_its_column_and_the_galaxy_s_own_value(
    real: Build, kind: str, modality: str, mode: str, index: int, column: str, name: str
) -> None:
    """A catalog view reads ``COLUMN: value``, its galaxy's observed or predicted value to at least 3 significant figures."""
    views = text_views.documents(
        real, (kind, modality), GALAXIES, np.random.default_rng(0), Serial()
    )

    for view, galaxy in zip(views, GALAXIES.tolist(), strict=True):
        label, value = view.split(": ")
        assert label == name
        expected = (
            real.source[galaxy][column]
            if kind == "observed"
            else real.aion_predictions.prediction(mode, [galaxy])[0, index]
        )
        np.testing.assert_allclose(float(value), expected, rtol=5e-3)


def test_sampled_views_draw_each_galaxy_from_its_own_predictions(
    real: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sample view is drawn from its own galaxy's predicted distributions, of its mode."""
    monkeypatch.setattr(
        text_views.aion_predictions,
        "sampled",
        lambda rows, mode, rng, basis: rows.table_values(mode)[:, :, 7],
    )

    views = text_views.documents(
        real, ("sample", "tok_a_y"), GALAXIES, np.random.default_rng(0), Serial()
    )

    stored = real.predictions.take(GALAXIES, QUERY_COLUMNS["hsc_table"])
    np.testing.assert_allclose(
        [float(view.removeprefix("a_y: ")) for view in views],
        stored.table_values("hsc_table")[:, 4, 7],
        rtol=5e-3,
    )


def ink(picture: PIL.Image.Image) -> np.ndarray:
    """Which pixels inside the plot's frame are dark."""
    dark = np.asarray(picture.convert("L")) < 128
    columns = np.flatnonzero(dark.mean(axis=0) > 0.6)
    lines = np.flatnonzero(dark.mean(axis=1) > 0.6)
    return dark[lines[0] + 3 : lines[-1] - 2, columns[0] + 3 : columns[-1] - 2]


@pytest.mark.parametrize("survey", ["desi", "sdss"])
def test_a_plotted_spectrum_shows_its_shape_at_its_wavelengths(survey: str) -> None:
    """A spectrum's line is highest where its flux peaks along the survey's wavelength range, is drawn alike whatever its brightness, and is not squeezed by flux outside that range or left out by blank flux."""
    low, high = text_views.SPECTRUM_RANGES[survey]
    wavelength = np.linspace(3500, 10463, 8704)
    flux = 1 + np.exp(-(((wavelength - 7000) / 60) ** 2) / 2)
    outside = np.where((wavelength > low - 20) & (wavelength < high + 20), flux, 1e6)
    blank = np.where((wavelength > 5000) & (wavelength < 5400), np.nan, flux)

    plain, bright, spiked, gapped = (
        ink(text_views.plotted(wavelength, values, survey, 2))
        for values in (flux, 1000 * flux, outside, blank)
    )

    heights = np.where(plain.any(axis=0), plain.argmax(axis=0), len(plain))
    peak = np.flatnonzero(heights == heights.min()).mean() / plain.shape[1]
    np.testing.assert_allclose(peak, (7000 - low) / (high - low), atol=0.01)
    np.testing.assert_array_equal(bright, plain)
    np.testing.assert_array_equal(spiked, plain)
    shown = gapped.any(axis=0)
    place = np.linspace(low, high, len(shown))
    assert not shown[(place > 5020) & (place < 5380)].any()
    assert shown[(place > 5500) & (place < high - 50)].all()


def test_a_spectrum_without_any_flux_still_plots() -> None:
    """A fully masked spectrum gives an empty plot, not an error."""
    wavelength = np.linspace(3500, 10463, 8704)

    found = text_views.plotted(wavelength, np.full(8704, np.nan), "desi", 1)

    assert not ink(found).any()
