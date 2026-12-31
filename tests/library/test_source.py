import math
from io import BytesIO

import numpy as np
import pyarrow as pa
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from datasets import Dataset
from PIL import Image

from alphauniverse.config import (
    HSC_BANDS,
    HSC_ZERO_POINT,
    LS_BANDS,
    LS_ZERO_POINT,
    REDSHIFT_COLUMNS,
    REDSHIFT_LIMIT,
    TOKEN_SURVEYS,
)
from alphauniverse.source import (
    color,
    image,
    predicted_image,
    redshift,
    samples,
)


def test_color_maps_bands_by_letter_g_to_blue_and_z_to_red() -> None:
    """Coloring finds each band by name, whatever order the bands come in."""
    half = MODALITY_INFO["tok_image"]["input_size"] // 2
    flux = np.zeros(
        (
            5,
            MODALITY_INFO["tok_image"]["input_size"],
            MODALITY_INFO["tok_image"]["input_size"],
        ),
        dtype=np.float32,
    )
    flux[0, :, half:] = 1
    flux[3, :, :half] = 1
    flux[4] = 1

    with Image.open(BytesIO(color(flux, ["z", "i", "r", "g", "y"]))) as png:
        left, right = (
            png.getpixel((0, 0)),
            png.getpixel((MODALITY_INFO["tok_image"]["input_size"] - 1, 0)),
        )

    assert left[2] > left[0]
    assert right[0] > right[2]


def test_a_pixel_s_color_is_the_legacy_survey_viewer_s_stretch_of_its_flux() -> None:
    """Each band is scaled, then all are brightened by one arcsinh stretch of their mean, so a pixel keeps its color; negative flux adds nothing."""
    size = MODALITY_INFO["tok_image"]["input_size"]
    pixel = {"g": 0.004, "r": 0.02, "i": 0.03, "z": -1.0, "y": 50.0}
    flux = np.stack([np.full((size, size), value) for value in pixel.values()])

    with Image.open(BytesIO(color(flux, list(pixel)))) as png:
        found = png.getpixel((0, 0))

    g, r, i = 0.004 * 6.0 + 0.03, 0.02 * 3.4 + 0.03, 0.03 * 3.0 + 0.03
    mean = (g + r + i) / 4
    stretch = math.asinh(20 * mean) / math.sqrt(20) / mean
    expected = (0.25 * i, 0.5 * r + 0.5 * i, 0.75 * g + 0.25 * r)
    np.testing.assert_allclose(found, np.array(expected) * stretch * 255, atol=1)


def test_samples_drop_padding_and_blank_masked_flux() -> None:
    """Spectra drop padding wavelengths and blank masked flux."""
    cell = pa.scalar(
        {
            "lambda": [-1.0, 4000.0, 4001.0],
            "flux": [9.0, 1.0, 2.0],
            "mask": [True, False, True],
        }
    )

    kept = samples(cell)

    np.testing.assert_array_equal(kept["wavelength"], [4000.0, 4001.0])
    np.testing.assert_array_equal(kept["flux"], [1.0, np.nan])
    assert kept["flux"].dtype == np.float32


def test_ls_images_color_their_flux_as_predicted_images_do() -> None:
    """Observed and predicted Legacy Survey images are colored the same way."""
    size = MODALITY_INFO["tok_image"]["input_size"]
    flux = np.random.default_rng(0).uniform(0, 0.5, (4, size, size))
    flux = flux.astype(np.float32)
    bands = [name.lower() for name in LS_BANDS]
    rows = Dataset.from_dict(
        {TOKEN_SURVEYS["ls"]: [{"band": bands, "flux": flux.tolist()}]}
    )

    assert image(rows, 0, "ls") == predicted_image(flux, "ls")


@pytest.mark.parametrize(("band", "channel"), [("g", 2), ("r", 1), ("i", 1), ("z", 0)])
def test_hsc_images_color_each_filter_in_place_in_the_center_crop(
    band: str, channel: int
) -> None:
    """HSC images keep each filter's color and pixel position through the center crop."""
    bands = [name.lower() for name in HSC_BANDS]
    flux = np.zeros(
        (
            len(bands),
            MODALITY_INFO["tok_image"]["input_size"] + 8,
            MODALITY_INFO["tok_image"]["input_size"] + 8,
        ),
        dtype=np.float32,
    )
    flux[bands.index(f"hsc-{band}"), 4, 5] = 100.0
    rows = Dataset.from_dict(
        {TOKEN_SURVEYS["hsc"]: [None, {"band": bands, "flux": flux.tolist()}]}
    )

    assert image(rows, 0, "hsc") is None
    with Image.open(BytesIO(image(rows, 1, "hsc"))) as png:
        pixels = np.asarray(png.convert("RGB"))
    assert pixels.shape == (
        MODALITY_INFO["tok_image"]["input_size"],
        MODALITY_INFO["tok_image"]["input_size"],
        3,
    )
    brightest = np.unravel_index(pixels.sum(axis=2).argmax(), pixels.shape[:2])
    assert brightest == (0, 1)
    assert pixels[0, 1].argmax() == channel


def test_an_hsc_aion_prediction_is_colored_from_nanomaggies_as_a_legacy_survey_one() -> (
    None
):
    """HSC predictions are converted to nanomaggies before coloring, as Legacy Survey ones are."""
    rng = np.random.default_rng(0)
    flux = rng.uniform(
        0,
        0.5,
        (
            4,
            MODALITY_INFO["tok_image"]["input_size"],
            MODALITY_INFO["tok_image"]["input_size"],
        ),
    )
    hsc = np.concatenate(
        [
            flux * 10 ** (0.4 * (HSC_ZERO_POINT - LS_ZERO_POINT)),
            rng.uniform(
                0,
                50,
                (
                    1,
                    MODALITY_INFO["tok_image"]["input_size"],
                    MODALITY_INFO["tok_image"]["input_size"],
                ),
            ),
        ]
    )

    assert predicted_image(hsc, "hsc") == predicted_image(flux, "ls")


@pytest.mark.parametrize(
    ("desi", "sdss", "expected"),
    [
        ((0.5, False), (0.51, False), "desi"),
        ((0.5, True), (0.51, False), "sdss"),
        ((REDSHIFT_LIMIT + 0.5, False), (0.51, False), "sdss"),
        ((float("nan"), False), (0.51, False), "sdss"),
        ((-0.001, False), (None, None), "desi"),
        ((1.5, False), (None, None), "desi"),
        ((None, None), (0.51, True), None),
    ],
)
def test_aion_gets_the_first_usable_redshift_desi_before_sdss(
    desi: tuple[float | None, bool | None],
    sdss: tuple[float | None, bool | None],
    expected: str | None,
) -> None:
    """AION gets DESI's redshift when usable, else SDSS's, else none."""
    row = {
        column: value
        for (value_column, _, warning_column), (measured, flagged) in zip(
            REDSHIFT_COLUMNS.values(), (desi, sdss), strict=True
        )
        for column, value in ((value_column, measured), (warning_column, flagged))
    }

    assert redshift(row) == expected
