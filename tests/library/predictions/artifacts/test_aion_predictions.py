from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum, LegacySurveyImage

from alphauniverse.build import Build
from alphauniverse.config import (
    AION_SPECTRUM_GRID,
    HSC_BANDS,
    IMAGE_MODES,
    KEPT,
    LS_BANDS,
    MODES,
    QUERY_COLUMNS,
    REDSHIFT,
    REDSHIFT_COLUMNS,
    SPECTRUM_MODES,
    TOKEN_SURVEYS,
    TOP_CODES,
    every_mode,
)
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.artifacts import aion_predictions
from alphauniverse.source import samples
from tests.products import (
    GALAXIES,
    ArrayRows,
    FakePredictions,
    certain,
    dense,
    observed_galaxies,
    write_predictions,
)

VOCABULARY = MODALITY_INFO["tok_image"]["vocab_size"]
CROP = slice(32, 128)
"""The central 96 of a source image's 160 pixels."""


def certain_of_own_tokens(row: dict) -> tuple[ArrayRows, FakePredictions]:
    """Predictions certain of the tokens a real galaxy, seen by every survey, has."""
    groups = encode_module.tokenize(row)
    codes = {
        mode: groups[survey][aion_predictions.MODALITIES[mode].token_key][0, -count:]
        for modes, count in (
            (IMAGE_MODES, LegacySurveyImage.num_tokens),
            (SPECTRUM_MODES, DESISpectrum.num_tokens - 1),
        )
        for mode, survey in modes.items()
    }
    for mode, modalities in aion_predictions.TABLE_MODALITIES.items():
        group = groups[mode.removesuffix("_table")]
        codes[mode] = torch.cat([group[item.token_key][0] for item in modalities])
    return certain({mode: found.cpu().numpy() for mode, found in codes.items()})


def test_predictions_certain_of_a_galaxy_s_tokens_look_like_its_observations() -> None:
    """Predicted images carry each band's flux in the survey's own units, and predicted spectra follow the observed ones, relative to their mean, on AION's wavelength grid."""
    row = observed_galaxies().slice(0, 1).to_pylist()[0]
    rows, bases = certain_of_own_tokens(row)

    found = aion_predictions.aion_predictions(rows, predictions.fitted_basis(bases))

    for mode, bands in (("ls_image", LS_BANDS), ("hsc_image", HSC_BANDS)):
        cell = row[TOKEN_SURVEYS[IMAGE_MODES[mode]]]
        names = [name.upper() for name in cell["band"]]
        observed = np.asarray(cell["flux"])[:, CROP, CROP].sum(axis=(1, 2))
        np.testing.assert_allclose(
            found[mode][0].sum(axis=(1, 2)),
            observed[[names.index(band) for band in bands]],
            rtol=0.12,
            err_msg=mode,
        )
    for mode, survey in SPECTRUM_MODES.items():
        wavelength, flux = samples(
            observed_galaxies()[TOKEN_SURVEYS[survey]][0]
        ).values()
        kept = np.isfinite(flux)
        inside = (AION_SPECTRUM_GRID > wavelength[0]) & (
            AION_SPECTRUM_GRID < wavelength[-1]
        )
        observed = np.interp(AION_SPECTRUM_GRID, wavelength[kept], flux[kept])
        smoothed = [
            np.convolve(values[inside], np.full(32, 1 / 32), mode="valid")
            for values in (found[mode][0], observed)
        ]
        assert np.corrcoef(smoothed)[0, 1] > 0.97, mode
        np.testing.assert_allclose(
            found[mode][0][inside].mean(), 1, atol=0.2, err_msg=mode
        )


def test_a_catalog_prediction_certain_of_a_galaxy_s_tokens_is_near_its_own_values() -> (
    None
):
    """Each predicted catalog value and redshift is close to the galaxy's own value of that column, in the column's units."""
    row = observed_galaxies().slice(1, 1).to_pylist()[0]
    rows, bases = certain_of_own_tokens(row)

    found = aion_predictions.aion_predictions(rows, predictions.fitted_basis(bases))

    np.testing.assert_allclose(
        found[REDSHIFT][0, 0], row[REDSHIFT_COLUMNS["desi"][0]], atol=0.01
    )
    for mode, values in (
        ("ls_table", encode_module.LS_TABLE_VALUES),
        ("hsc_table", encode_module.HSC_TABLE_VALUES),
    ):
        for predicted, (modality, column) in zip(found[mode][0], values, strict=True):
            # AION reads a flux in logarithm: a negative one has no value of its own.
            if modality.name.startswith("FLUX") and row[column] < 0:
                continue
            np.testing.assert_allclose(
                predicted, row[column], rtol=0.15, err_msg=column
            )


def test_an_uncertain_prediction_decodes_the_mean_of_the_codes_vectors() -> None:
    """At every slot the decoder is given the codebook's vectors weighted by the slot's whole distribution."""
    store = FakePredictions()
    write_predictions(store, 1)
    rows = store.take([0], every_mode(QUERY_COLUMNS))
    basis = predictions.fitted_basis(store)

    for mode in (*IMAGE_MODES, *SPECTRUM_MODES):
        distributions = dense(rows, store, mode, TOP_CODES)
        with torch.inference_mode():
            vectors = aion_predictions.codebook(
                aion_predictions.decoder(mode), distributions.shape[-1]
            )
            found = (
                aion_predictions.image_latents(rows, IMAGE_MODES[mode], vectors)
                if mode in IMAGE_MODES
                else aion_predictions.spectrum_latents(
                    rows, SPECTRUM_MODES[mode], vectors, basis
                )
            )
        np.testing.assert_allclose(
            found.cpu().numpy(),
            distributions @ vectors.double().cpu().numpy(),
            atol=1e-4,
            err_msg=mode,
        )


def test_a_sample_of_a_certain_prediction_is_its_aion_prediction() -> None:
    """In every mode, sampling where one code has all the probability gives what that code decodes to."""
    row = observed_galaxies().slice(0, 1).to_pylist()[0]
    rows, bases = certain_of_own_tokens(row)
    basis = predictions.fitted_basis(bases)
    expected = aion_predictions.aion_predictions(rows, basis)

    for mode in MODES:
        found = aion_predictions.sampled(rows, mode, np.random.default_rng(0), basis)

        np.testing.assert_allclose(
            found, expected[mode], rtol=1e-3, atol=1e-3, err_msg=mode
        )


def test_every_galaxy_s_predictions_are_stored_in_galaxy_order_under_their_mode(
    products: Build,
) -> None:
    """Building the AION predictions stores each galaxy's own prediction in every mode at its row."""
    write_predictions(products.predictions, GALAXIES)

    aion_predictions.generate_aion_predictions(products)

    galaxies = [5, 1]
    alone = aion_predictions.aion_predictions(
        products.predictions.take(galaxies, every_mode(QUERY_COLUMNS)),
        predictions.fitted_basis(products.predictions),
    )
    assert alone.keys() == set(MODES)
    for mode, expected in alone.items():
        np.testing.assert_allclose(
            products.aion_predictions.prediction(mode, galaxies),
            expected,
            rtol=1e-3,
            atol=1e-4,
            err_msg=mode,
        )


@pytest.mark.parametrize(
    ("decoded", "expected"),
    [
        ([1.0, 2.0, 3.0, 1e9], [1.0, 2.0, 3.0, 3.0]),
        ([1.0, 2.0, np.nan, np.nan], [1.0, 2.0, 2.0, np.nan]),
    ],
)
def test_a_scalar_codec_s_open_top_bin_takes_its_lower_edge(
    decoded: list[float], expected: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scalar codec's open-ended top bin is valued at its lower edge, not infinity."""
    quantizer = SimpleNamespace(
        codebook_size=len(decoded), decode=torch.tensor(decoded).__getitem__
    )
    monkeypatch.setattr(
        aion_predictions, "loaded", lambda _: SimpleNamespace(quantizer=quantizer)
    )

    found = aion_predictions.bin_values(REDSHIFT)

    np.testing.assert_array_equal(found[0, : len(decoded)], expected)
    assert np.isnan(found[0, len(decoded) :]).all()


def test_quantiles_skip_bins_without_a_value() -> None:
    """Quantiles skip bins the codec gives no value."""
    values = np.array([[1.0, 3.0, np.nan, 5.0]], np.float32)
    probabilities = np.array([[[0.2, 0.2, 0.5, 0.1]]], np.float32)

    found = [
        aion_predictions.quantiles(probabilities, values, share)
        for share in (0.16, 0.5, 0.84)
    ]

    np.testing.assert_array_equal(found, [[[1.0]], [[3.0]], [[5.0]]])


class Even:
    """Draws that cover the unit interval, both ends included, or the integers
    below a bound, evenly."""

    def random(self, shape: tuple[int, ...]) -> np.ndarray:
        found = np.linspace(0, np.nextafter(1.0, 0.0), int(np.prod(shape)))
        return found.reshape(shape)

    def integers(self, bound: int, size: tuple[int, ...]) -> np.ndarray:
        return (np.arange(np.prod(size)) % bound).reshape(size)


def test_entries_are_drawn_in_proportion_to_their_weight_and_never_at_zero() -> None:
    """Draws follow the weights, normalized or not, and never pick an entry of zero weight, even at the ends of the unit interval."""
    weights = torch.tensor([0.0, 1.0, 0.0, 3.0, 0.0]).expand(4000, -1)

    found = aion_predictions.drawn(weights, Even())

    counts = torch.bincount(found.cpu(), minlength=5).numpy()
    assert counts[[0, 2, 4]].sum() == 0
    np.testing.assert_allclose(counts[[1, 3]], [1000, 3000], atol=2)


@pytest.mark.parametrize("survey", IMAGE_MODES.values())
def test_the_tail_draws_every_code_a_cell_does_not_store_equally_often(
    survey: str,
) -> None:
    """Where a cell's probability is all outside its stored codes, every other code of the vocabulary, and no stored one, is drawn alike."""
    unstored = VOCABULARY - TOP_CODES
    galaxies = -(-unstored // LegacySurveyImage.num_tokens)
    cells = (galaxies, LegacySurveyImage.num_tokens)
    inner = np.random.default_rng(0).permutation(np.arange(1, VOCABULARY - 1))
    codes = np.concatenate([[0, VOCABULARY - 1], inner[: TOP_CODES - 2]])
    kept, rest = np.split(np.broadcast_to(codes, (*cells, TOP_CODES)), [KEPT], axis=-1)
    rows = ArrayRows(
        {
            ("image_codes", survey): kept.astype(np.uint16),
            ("image_query_codes", survey): rest.astype(np.uint16),
            ("image_probabilities", survey): np.zeros(kept.shape, np.float32),
            ("image_query_probabilities", survey): np.zeros(rest.shape, np.float16),
            ("image_rest", survey): np.ones(cells, np.float32),
            ("image_tails", survey): np.ones(cells, np.float32),
        }
    )

    found = aion_predictions.sampled_image_codes(rows, survey, Even()).cpu().numpy()

    assert sorted(found.ravel()[:unstored]) == sorted(
        set(range(VOCABULARY)) - set(codes.tolist())
    )
