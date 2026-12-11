"""Each galaxy's observed images, spectra and catalog values on the grid of its AION
prediction, with their inverse variances.
"""

import numpy as np
import pyarrow as pa
from aion.fourm.modality_info import MODALITY_INFO

from alphauniverse.config import (
    HSC_BANDS,
    IMAGE_MODES,
    LS_BANDS,
    SPECTRUM_MODES,
    TOKEN_SURVEYS,
    ImageSurvey,
)
from alphauniverse.data import data
from alphauniverse.predictions.artifacts import aion_predictions, observations
from benchmarks.common import source


def spectra(survey: str, galaxies: np.ndarray) -> pa.StructArray:
    return observations.taken(source().data.column(TOKEN_SURVEYS[survey]), galaxies)


def valid_samples(cells: pa.StructArray, row: int) -> tuple[np.ndarray, ...]:
    wavelength, flux, ivar, mask = (
        np.asarray(cells.field(field)[row].values)
        for field in ("lambda", "flux", "ivar", "mask")
    )
    valid = (wavelength > 0) & (ivar > 0) & ~mask
    return wavelength[valid], flux[valid], ivar[valid]


def pixels(field: pa.ListArray, galaxies: int, bands: int) -> np.ndarray:
    values = field.flatten().flatten().flatten().to_numpy()
    size = round((len(values) / (galaxies * bands)) ** 0.5)
    start = round((size - MODALITY_INFO["tok_image"]["input_size"]) / 2)
    crop = slice(start, start + MODALITY_INFO["tok_image"]["input_size"])
    return values.reshape(galaxies, bands, size, size)[:, :, crop, crop]


def images(survey: ImageSurvey, galaxies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = int(galaxies[0])
    cells = observations.covering(source().data.column(TOKEN_SURVEYS[survey]), galaxies)
    found = np.flatnonzero(cells.is_valid().to_numpy(zero_copy_only=False))
    if not np.array_equal(found + first, galaxies):
        raise ValueError(f"{survey} images are not the galaxies observed in it")
    fields = dict(zip(cells.type.names, cells.flatten(), strict=True))
    names = np.asarray(fields["band"].flatten()).reshape(len(galaxies), -1)
    bands = HSC_BANDS if survey == "hsc" else LS_BANDS
    if not (np.char.upper(names.astype(str)) == bands).all():
        raise ValueError(f"{survey} bands are not stored as {bands}")
    return (
        pixels(fields["flux"], len(galaxies), len(bands)),
        pixels(fields["ivar"], len(galaxies), len(bands)),
    )


def gridded(
    cells: pa.StructArray, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weighted = np.zeros((len(cells), len(grid)))
    information = np.zeros((len(cells), len(grid)))
    squares = np.zeros(len(cells))
    for row in range(len(cells)):
        wavelength, flux, ivar = valid_samples(cells, row)
        position = np.interp(wavelength, grid, np.arange(len(grid)))
        low = np.minimum(position.astype(int), len(grid) - 2)
        upper = position - low
        for index, share in ((low, 1 - upper), (low + 1, upper)):
            weighted[row] += np.bincount(index, share * ivar * flux, len(grid))
            information[row] += np.bincount(index, share * ivar, len(grid))
        squares[row] = ivar @ flux**2
    return weighted, information, squares


def measured(
    mode: str, galaxies: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if mode in SPECTRUM_MODES:
        grid = aion_predictions.decoder(mode).latent_grid.wavelength.cpu().numpy()
        return gridded(spectra(SPECTRUM_MODES[mode], galaxies), grid)
    if mode in IMAGE_MODES:
        flux, ivar = images(IMAGE_MODES[mode], galaxies)
        kept = ivar > 0
        information = np.where(kept, ivar, 0)
    else:
        flux, errors = observations.table_values(
            data().tokens, source(), mode, galaxies
        )
        kept = np.isfinite(flux) & (errors > 0)
        information = np.where(kept, errors, np.inf) ** -2.0
    values = np.where(kept, flux, 0).reshape(len(galaxies), -1)
    information = information.reshape(len(galaxies), -1)
    return information * values, information, (information * values**2).sum(axis=1)
