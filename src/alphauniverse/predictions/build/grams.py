from collections.abc import Callable
from typing import NamedTuple, Protocol

import numpy as np
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import LegacySurveyImage
from tqdm import tqdm

from alphauniverse.config import (
    IMAGE_MODES,
    PROBABILITY_FLOOR,
    SPECTRUM_MODES,
    SPECTRUM_TOKEN_FLOOR,
    TOKEN_GRAMS,
    WIDTHS,
    device,
    load_arrays,
    save_arrays,
)
from alphauniverse.predictions import store as predictions

ALIGNMENT = 32
ROWS = 64 * LegacySurveyImage.num_tokens


class Grams(Protocol):
    """Each token gram: every galaxy's score against every galaxy, in ``tokens`` order."""

    def gram(self, name: str) -> np.ndarray:
        """The gram named in ``TOKEN_GRAMS``, ``float32``, galaxies × galaxies."""
        ...

    def save(self, name: str, gram: np.ndarray) -> None: ...


class GramFiles:
    def gram(self, name: str) -> np.ndarray:
        return load_arrays(f"token_gram_{name}")["gram"]

    def save(self, name: str, gram: np.ndarray) -> None:
        save_arrays(f"token_gram_{name}", {"gram": gram})


GRAMS_STORE: Grams = GramFiles()


class Forms(NamedTuple):
    dense: Callable[[slice], torch.Tensor]
    shift: float
    floor: float
    count: int


def padded(vocabulary: int) -> int:
    return vocabulary + -vocabulary % ALIGNMENT


def stacked(
    parts: Callable[[predictions.PredictionRows], tuple[np.ndarray, ...]],
) -> list[torch.Tensor]:
    count = predictions.PREDICTIONS_STORE.count()
    stored, start = [], 0
    for rows in predictions.PREDICTIONS_STORE.batches():
        tensors = [torch.tensor(array) for array in parts(rows)]
        if not stored:
            stored = [
                tensor.new_empty((count, *tensor.shape[1:]), device=device())
                for tensor in tensors
            ]
        for target, tensor in zip(stored, tensors, strict=True):
            target[start : start + rows.num_rows] = tensor
        start += rows.num_rows
    return stored


def image_forms(survey: str) -> Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray, ...]:
        codes, probabilities, spread = predictions.query_image_tokens(
            rows, survey, slice(None)
        )
        return codes.astype(np.int64), probabilities, spread

    codes, probabilities, spread = stacked(parts)

    def dense(part: slice) -> torch.Tensor:
        tile = spread.new_zeros(
            (*spread[part].shape, padded(MODALITY_INFO["tok_image"]["vocab_size"]))
        )
        tile[..., : MODALITY_INFO["tok_image"]["vocab_size"]] = spread[part, :, None]
        return tile.scatter_(-1, codes[part], probabilities[part])

    return Forms(dense, 0.0, PROBABILITY_FLOOR, predictions.PREDICTIONS_STORE.count())


def spectrum_forms(survey: str) -> Forms:
    _, _, mean_square, projected_mean = predictions.basis()[survey]
    (coefficients,) = stacked(
        lambda rows: (
            predictions.spectrum_token_coefficients(rows, survey, slice(None))
            + projected_mean,
        ),
    )
    return Forms(
        lambda part: coefficients[part],
        float(mean_square - projected_mean @ projected_mean),
        SPECTRUM_TOKEN_FLOOR,
        predictions.PREDICTIONS_STORE.count(),
    )


def table_forms(mode: str) -> Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray]:
        values = rows.table_values(mode)
        padding = padded(values.shape[-1]) - values.shape[-1]
        return (np.pad(values, ((0, 0), (0, 0), (0, padding))),)

    (values,) = stacked(parts)
    return Forms(
        lambda part: values[part],
        0.0,
        PROBABILITY_FLOOR,
        predictions.PREDICTIONS_STORE.count(),
    )


def forms(mode: str) -> Forms:
    if mode in IMAGE_MODES:
        return image_forms(IMAGE_MODES[mode])
    if mode in SPECTRUM_MODES:
        return spectrum_forms(SPECTRUM_MODES[mode])
    return table_forms(mode)


def summed(overlaps: torch.Tensor, forms: Forms, dim: int) -> torch.Tensor:
    return (
        (overlaps + forms.shift)
        .clamp_min_(forms.floor)
        .log_()
        .sum(dim, dtype=torch.float64)
    )


def scores(
    left: torch.Tensor, right: torch.Tensor, forms: Forms
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    count, slots, _ = left.shape
    products = (left.flatten(0, 1) @ right.flatten(0, 1).T).view(
        count, slots, len(right), slots
    )
    return (
        summed(products.diagonal(dim1=1, dim2=3), forms, -1),
        summed(products.amax(dim=3), forms, 1),
        summed(products.amax(dim=1), forms, 2),
    )


def gram(mode: str, galaxies: Forms) -> dict[str, torch.Tensor]:
    size = ROWS // WIDTHS[mode]
    found = {
        name: torch.empty(galaxies.count, galaxies.count, device=device())
        for name in TOKEN_GRAMS[mode]
    }
    for first in tqdm(range(0, galaxies.count, size), desc=mode):
        rows = slice(first, first + size)
        left = galaxies.dense(rows)
        for second in range(first, galaxies.count, size):
            columns = slice(second, second + size)
            right = left if second == first else galaxies.dense(columns)
            same, forward, backward = scores(left, right, galaxies)
            for matrix, direct, transposed in zip(
                found.values(), (same, forward), (same.T, backward.T)
            ):
                matrix[rows, columns] = direct
                if second > first:
                    matrix[columns, rows] = transposed
    return found


def generate_token_grams() -> None:
    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    try:
        for mode in TOKEN_GRAMS:
            for name, matrix in gram(mode, forms(mode)).items():
                GRAMS_STORE.save(name, matrix.cpu().numpy())
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous
