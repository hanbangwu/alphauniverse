from dataclasses import replace

import numpy as np
import pytest
import torch
from aion.codecs.base import Codec
from aion.modalities import DESISpectrum, HSCImage, LegacySurveyImage, SDSSSpectrum, Z

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    HSC_BANDS,
    LS_BANDS,
    OBJECT_ID,
    REDSHIFT,
    REDSHIFT_COLUMNS,
    STORE_COLUMNS,
    TOKEN_SURVEYS,
    device,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.encoding.store import galaxy_rows
from alphauniverse.predictions.artifacts.predictions import inputs
from alphauniverse.source import samples
from tests.products import observed_galaxies, observed_source

IMAGES = {"ls": (LegacySurveyImage, LS_BANDS), "hsc": (HSCImage, HSC_BANDS)}
SPECTRA = {"desi": (DESISpectrum, 7808), "sdss": (SDSSSpectrum, 4800)}
CROP = slice(32, 128)
"""The central 96 of a source image's 160 pixels."""


@pytest.fixture(scope="module")
def row() -> dict:
    """A real galaxy every survey observed."""
    return observed_galaxies().slice(0, 1).to_pylist()[0]


def decoder(modality: type) -> Codec:
    return encode_module.codec()._load_codec(modality).to(device())


@pytest.mark.parametrize("survey", SPECTRA)
def test_spectra_tokenize_as_aion_main_pads_them(row: dict, survey: str) -> None:
    """A spectrum with the dataset's padding gives the tokens AION's own pipeline gives it without."""
    modality, length = SPECTRA[survey]
    cell = row[TOKEN_SURVEYS[survey]]
    observed = np.flatnonzero(np.asarray(cell["lambda"]) > 0)
    fields = {
        "flux": ("flux", torch.float32, 0.0),
        "ivar": ("ivar", torch.float32, 0.0),
        "wavelength": ("lambda", torch.float32, 99999.0),
        "mask": ("mask", torch.bool, True),
    }
    padded = {
        argument: torch.nn.functional.pad(
            torch.as_tensor(
                np.asarray(cell[field])[observed], dtype=dtype, device=device()
            )[None],
            (0, length - len(observed)),
            value=value,
        )
        for argument, (field, dtype, value) in fields.items()
    }
    dataset_pads = {"lambda": -1.0, "flux": 7.0, "ivar": 1.0, "mask": False}

    found = encode_module.spectrum(
        modality,
        {field: [*cell[field], *[pad] * 50] for field, pad in dataset_pads.items()},
    )

    expected = encode_module.codec().encode(modality(**padded))[modality.token_key]
    assert torch.equal(found, expected)


@pytest.mark.parametrize("survey", IMAGES)
def test_an_image_s_tokens_are_its_center_crop_s_with_bands_found_by_name(
    row: dict, survey: str
) -> None:
    """An image gives the codec's tokens of its central 96 pixels, whatever order its bands come in."""
    modality, bands = IMAGES[survey]
    cell = row[TOKEN_SURVEYS[survey]]
    flux = np.asarray(cell["flux"], np.float32)
    names = [name.upper() for name in cell["band"]]
    crop = flux[[names.index(band) for band in bands], CROP, CROP]

    found = encode_module.image(
        modality, {"band": cell["band"][::-1], "flux": flux[::-1]}, bands
    )

    expected = encode_module.codec().encode(
        modality(flux=torch.from_numpy(crop)[None].to(device()), bands=bands)
    )[modality.token_key]
    assert torch.equal(found, expected.reshape(1, -1))


@torch.inference_mode()
def test_a_galaxy_s_tokens_decode_to_what_its_surveys_observed(row: dict) -> None:
    """Decoded, a real galaxy's tokens give back each band's flux and each spectrum's shape and brightness."""
    groups = encode_module.tokenize(row)

    for survey, (modality, bands) in IMAGES.items():
        cell = row[TOKEN_SURVEYS[survey]]
        names = [name.upper() for name in cell["band"]]
        observed = np.asarray(cell["flux"])[:, CROP, CROP].sum(axis=(1, 2))
        # A Legacy Survey band first makes the codec return nanomaggies, zero point 22.5.
        decoded = decoder(modality).decode(
            groups[survey][modality.token_key], bands=(LS_BANDS[0], *bands)
        )
        zero_point = 27.0 if survey == "hsc" else 22.5
        np.testing.assert_allclose(
            decoded.flux[0, 1:].sum(dim=(1, 2)).cpu().numpy()
            * 10 ** (0.4 * (zero_point - 22.5)),
            observed[[names.index(band) for band in bands]],
            rtol=0.12,
            err_msg=survey,
        )
    for survey, (modality, _) in SPECTRA.items():
        cell = observed_galaxies()[TOKEN_SURVEYS[survey]][0]
        wavelength, flux = samples(cell).values()
        kept = np.isfinite(flux)
        inside = (AION_SPECTRUM_GRID > wavelength[0]) & (
            AION_SPECTRUM_GRID < wavelength[-1]
        )
        observed = np.interp(AION_SPECTRUM_GRID, wavelength[kept], flux[kept])[inside]
        decoded = decoder(modality).decode(groups[survey][modality.token_key])
        found = decoded.flux[0].cpu().numpy()[inside]
        smoothed = [
            np.convolve(values, np.full(32, 1 / 32), mode="valid")
            for values in (found, observed)
        ]
        assert np.corrcoef(smoothed)[0, 1] > 0.97, survey
        np.testing.assert_allclose(found.mean(), observed.mean(), rtol=0.05)


@torch.inference_mode()
def test_the_redshift_token_is_the_usable_survey_s_redshift(row: dict) -> None:
    """A galaxy whose DESI redshift is flagged is given its SDSS redshift, not DESI's."""
    value, _, warning = REDSHIFT_COLUMNS["desi"]
    sdss, _, _ = REDSHIFT_COLUMNS["sdss"]

    groups = encode_module.tokenize(row | {value: 3.0, warning: True, sdss: 0.5})

    decoded = decoder(Z).decode(groups[REDSHIFT][Z.token_key])
    np.testing.assert_allclose(decoded.value.cpu(), 0.5, atol=0.01)


def test_a_survey_s_embeddings_follow_the_order_of_its_tokens(
    shallow: None, row: dict
) -> None:
    """Each survey's vectors are its own tokens', one per token, in the order its tokens are stored."""
    groups = encode_module.tokenize(row)
    _, modality_mask = encode_module.encode(groups)

    positions = encode_module.by_survey(
        np.arange(len(modality_mask)), groups, modality_mask
    )

    information = encode_module.model().modality_info
    for survey, group in groups.items():
        assert modality_mask[positions[survey]].tolist() == [
            information[key]["id"] for key, slot in group.items() for _ in slot[0]
        ]
    assert sorted(np.concatenate(list(positions.values()))) == list(
        range(len(modality_mask))
    )


def test_the_stores_give_back_what_aion_read_and_returned_for_each_galaxy(
    shallow: None, products: Build
) -> None:
    """Each galaxy's row holds the tokens AION was given, as the predictions read them back, and AION's embedding of each, with nothing for a survey that never observed it."""
    source = observed_source([("hsc", "sdss"), (), ("desi", "sdss"), ("hsc", "desi")])

    encode_module.generate_embeddings(replace(products, source=source))

    tokens, embeddings = (
        list(galaxy_rows(store)) for store in (products.tokens, products.encoded)
    )
    for stored in (tokens, embeddings):
        assert [found["object_id"] for found in stored] == source[OBJECT_ID]
    for galaxy, row in enumerate(source):
        groups = encode_module.tokenize(row)
        given = {key: slot for group in groups.values() for key, slot in group.items()}
        found = inputs(tokens[galaxy])
        assert found.keys() == given.keys()
        for key, slot in given.items():
            assert found[key].tolist() == slot.tolist(), key
        vectors, modality_mask = encode_module.encode(groups)
        expected = encode_module.by_survey(vectors, groups, modality_mask)
        for survey in STORE_COLUMNS:
            cell = embeddings[galaxy][survey]
            assert (cell is None) == (survey not in groups)
            if cell is not None:
                np.testing.assert_allclose(cell, expected[survey], atol=1e-2, rtol=1e-2)
