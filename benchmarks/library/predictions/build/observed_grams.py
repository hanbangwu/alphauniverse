import modal
import numpy as np
import pyarrow as pa
import torch
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import DESISpectrum
from tqdm import tqdm

from alphauniverse.config import (
    GRAM_NAMES,
    IMAGE_MODES,
    MODES,
    SPECTRUM_MODES,
    TABLE_MODES,
    TOKEN_GRAMS,
    device,
    tensor,
)
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.build import aion_predictions, embeddings, observations
from alphauniverse.predictions.build.grams import ROWS
from benchmarks.artifacts import benchmark_artifact, benchmark_loaded, missing
from benchmarks.library.predictions.build import observations as benchmark_observations
from modal_app import CACHE_PATH, build_image, cache_volume
from server.config import CENTRAL

app = modal.App("alphauniverse-observed-grams")
image = build_image.add_local_python_source("modal_app")

BATCH = 256


def gathered(mode: str, galaxies: np.ndarray) -> list[torch.Tensor]:
    found = []
    for start in range(0, len(galaxies), BATCH):
        part = galaxies[start : start + BATCH]
        arrays = benchmark_observations.measured(mode, part)
        if not found:
            found = [
                torch.empty(
                    (len(galaxies), *values.shape[1:]),
                    dtype=torch.float64,
                    device=device(),
                )
                for values in arrays
            ]
        for target, values in zip(found, arrays, strict=True):
            target[start : start + len(part)] = torch.from_numpy(values)
    return found


def same_place(
    queries: torch.Tensor,
    reference: torch.Tensor,
    weighted: torch.Tensor,
    information: torch.Tensor,
    free: bool,
) -> torch.Tensor:
    reference = reference.double()
    reference_linear = weighted @ reference
    reference_square = information @ reference**2
    found = torch.empty(
        (len(queries), len(weighted)), dtype=torch.float64, device=device()
    )
    for start in range(0, len(queries), BATCH):
        rows = slice(start, start + BATCH)
        chunk = queries[rows].double()
        linear = chunk @ weighted.T
        square = chunk**2 @ information.T
        if free:
            found[rows] = 0.5 * (
                linear**2 / square - reference_linear**2 / reference_square
            )
        else:
            found[rows] = (linear - 0.5 * square) - (
                reference_linear - 0.5 * reference_square
            )
    return found


def saturation(
    reference: torch.Tensor,
    weighted: torch.Tensor,
    information: torch.Tensor,
    squares: torch.Tensor,
    free: bool,
) -> torch.Tensor:
    reference = reference.double()
    linear, square = weighted @ reference, information @ reference**2
    if free:
        return 0.5 * (squares - linear**2 / square)
    return 0.5 * (squares - 2 * linear + square)


def slotted(values: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in IMAGE_MODES:
        pixels = values.reshape(
            len(values),
            -1,
            MODALITY_INFO["tok_image"]["input_size"],
            MODALITY_INFO["tok_image"]["input_size"],
        )
        cells = torch.nn.functional.pixel_unshuffle(
            pixels, MODALITY_INFO["tok_image"]["patch_size"]
        )
        return cells.flatten(2).transpose(1, 2)
    return values.reshape(len(values), DESISpectrum.num_tokens - 1, -1)


def anywhere(left: torch.Tensor, right: torch.Tensor, symmetric: bool) -> torch.Tensor:
    slots = left.shape[1]
    size = ROWS // slots
    found = torch.empty((len(left), len(right)), device=device())
    for first in tqdm(range(0, len(left), size), desc="any position"):
        rows = slice(first, first + size)
        query = left[rows].flatten(0, 1)
        for second in range(first if symmetric else 0, len(right), size):
            columns = slice(second, second + size)
            gallery = right[columns]
            products = (query @ gallery.flatten(0, 1).T).view(
                -1, slots, len(gallery), slots
            )
            found[rows, columns] = products.amax(dim=3).sum(dim=1, dtype=torch.float64)
            if symmetric and second > first:
                found[columns, rows] = (
                    products.amax(dim=1).sum(dim=2, dtype=torch.float64).T
                )
    return found


def data_features(
    queries: torch.Tensor,
    reference: torch.Tensor,
    weighted: torch.Tensor,
    information: torch.Tensor,
    mode: str,
    kept: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    patches = slotted(queries, mode)[:, kept]
    reference = slotted(reference[None], mode)[0, kept].double()
    weighted = slotted(weighted, mode)[:, kept]
    information = slotted(information, mode)[:, kept]
    offsets = (weighted * reference - 0.5 * information * reference**2).sum(-1)
    offsets[information.sum(-1) == 0] = torch.inf
    return (
        torch.cat((patches, patches**2, torch.ones_like(patches[..., :1])), dim=-1),
        torch.cat(
            (weighted.float(), -0.5 * information.float(), -offsets[..., None].float()),
            dim=-1,
        ),
    )


def aion_prediction_features(
    scaled: torch.Tensor, mode: str, kept: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    patches = slotted(scaled, mode)[:, kept]
    norms = -0.5 * (patches**2).sum(-1, keepdim=True)
    ones = torch.ones_like(norms)
    return (
        torch.cat((patches, norms, ones), dim=-1),
        torch.cat((patches, ones, norms), dim=-1),
    )


def aion_prediction_gram(
    left: torch.Tensor, right: torch.Tensor | None = None
) -> torch.Tensor:
    left = left.double()
    right = left if right is None else right.double()
    halves = [0.5 * (part**2).sum(dim=1) for part in (left, right)]
    return left @ right.T - halves[0][:, None] - halves[1][None, :]


def at_depth(values: torch.Tensor, depth: torch.Tensor, mode: str) -> torch.Tensor:
    scaled = values * depth
    if mode in SPECTRUM_MODES:
        scaled /= scaled.norm(dim=1, keepdim=True)
    return scaled


def covered(depth: torch.Tensor, mode: str) -> torch.Tensor:
    return slotted(depth[None], mode)[0].sum(-1) > 0


def aion_prediction_grams(
    queries: torch.Tensor,
    depth: torch.Tensor,
    mode: str,
    gallery: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    left = at_depth(queries, depth, mode)
    right = None if gallery is None else at_depth(gallery, depth, mode)
    found = {mode: aion_prediction_gram(left, right)}
    if len(TOKEN_GRAMS[mode]) > 1:
        kept = covered(depth, mode)
        features = aion_prediction_features(left, mode, kept)
        if right is not None:
            features = features[0], aion_prediction_features(right, mode, kept)[1]
        found[f"{mode}_anywhere"] = anywhere(*features, symmetric=right is None)
    return found


def grams(mode: str) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    queries = torch.tensor(
        tensor(predictions.aion_predictions(mode)), device=device()
    ).flatten(1)
    reference = queries.median(dim=0).values
    galaxies = observations.observed(mode)
    weighted, information, squares = gathered(mode, galaxies)
    measured = (information > 0).any(dim=1)
    galaxies = galaxies[measured.cpu().numpy()]
    weighted, information, squares = (
        part[measured] for part in (weighted, information, squares)
    )
    free = mode in SPECTRUM_MODES
    matrices = {
        f"data_gram_{mode}": same_place(queries, reference, weighted, information, free)
    }
    references = {
        "reference": reference,
        "galleries": torch.from_numpy(galaxies),
        "saturation": saturation(reference, weighted, information, squares, free),
    }
    if free:
        own = queries[galaxies].double()
        amplitude = (own * weighted).sum(1) / (own**2 * information).sum(1)
        weighted *= amplitude[:, None]
        information *= amplitude[:, None] ** 2
        references["amplitudes"] = amplitude
    depth = information.median(dim=0).values.sqrt().float()
    references["depth"] = depth
    matrices |= {
        f"aion_prediction_gram_{name}": matrix
        for name, matrix in aion_prediction_grams(queries, depth, mode).items()
    }
    if len(TOKEN_GRAMS[mode]) > 1:
        matrices[f"data_gram_{mode}_anywhere"] = anywhere(
            *data_features(
                queries, reference, weighted, information, mode, covered(depth, mode)
            ),
            symmetric=False,
        )
    return matrices, references


def generate_observed_grams() -> None:
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    references = {}
    for mode in tqdm(MODES, desc="observed grams"):
        matrices, values = grams(mode)
        for role, matrix in matrices.items():
            np.save(benchmark_artifact(role), matrix.float().cpu().numpy())
        references |= {
            f"{mode}_{part}": tensor.cpu().numpy() for part, tensor in values.items()
        }
        del matrices
    np.savez(benchmark_artifact("observed_reference"), **references)


def deviation(moments: torch.Tensor) -> np.ndarray:
    means, squares = moments.chunk(2, dim=-1)
    return (squares - means**2).sum(dim=-1).mean(dim=-1).sqrt().cpu().numpy()


def widths(
    rows: pa.RecordBatch, depths: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    found = {}
    for mode, survey in IMAGE_MODES.items():
        vectors = aion_predictions.codebook(
            aion_predictions.decoder(mode), MODALITY_INFO["tok_image"]["vocab_size"]
        )
        moments = torch.cat((vectors, vectors**2), dim=-1)
        found[mode] = deviation(aion_predictions.image_latents(rows, survey, moments))
    for mode, survey in SPECTRUM_MODES.items():
        vectors = aion_predictions.codebook(
            aion_predictions.decoder(mode),
            MODALITY_INFO["tok_spectrum_desi"]["vocab_size"],
        )
        moments = torch.cat((vectors, vectors**2), dim=-1)
        found[mode] = deviation(
            aion_predictions.spectrum_latents(rows, survey, moments)
        )
    for mode in TABLE_MODES:
        probabilities, values = (
            predictions.table_value_probabilities(rows, mode),
            aion_predictions.bin_values(mode),
        )
        lower, upper = (
            aion_predictions.quantiles(probabilities, values, share)
            for share in CENTRAL
        )
        found[mode] = np.sqrt((((upper - lower) / 2 * depths[mode]) ** 2).mean(axis=1))
    return found


def predictive_widths() -> dict[str, np.ndarray]:
    with np.load(benchmark_artifact("observed_reference")) as references:
        depths = {mode: references[f"{mode}_depth"] for mode in MODES}
    count = predictions.predictions().num_rows
    found = {mode: np.empty(count, np.float32) for mode in MODES}
    start = 0
    for rows in tqdm(predictions.predictions().to_batches(), desc="widths"):
        for mode, values in widths(rows, depths).items():
            found[mode][start : start + rows.num_rows] = values
        start += rows.num_rows
    return found


def generate_aion_prediction_embeddings() -> None:
    widths = predictive_widths()
    for mode, names in TOKEN_GRAMS.items():
        for name in tqdm(names, desc=mode):
            found = embeddings.embedding(
                benchmark_loaded(f"aion_prediction_gram_{name}")
            )
            singular_values = found.pop("singular_values")
            np.savez(
                benchmark_artifact(f"aion_prediction_embedding_{name}"),
                singular_values=singular_values.cpu().numpy(),
                widths=widths[mode],
                **{
                    part: values.float().cpu().numpy() for part, values in found.items()
                },
            )


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=(16 * 1024, 64 * 1024),
    timeout=80 * 60,
    volumes={CACHE_PATH: cache_volume},
)
def observed_grams() -> None:
    grams_written = [
        f"{kind}_gram_{name}"
        for kind in ("data", "aion_prediction")
        for name in GRAM_NAMES
    ]
    if missing([*grams_written, "observed_reference"]):
        generate_observed_grams()
        cache_volume.commit()


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=(8 * 1024, 32 * 1024),
    timeout=10 * 60,
    volumes={CACHE_PATH: cache_volume},
)
def aion_prediction_embeddings() -> None:
    if missing([f"aion_prediction_embedding_{name}" for name in GRAM_NAMES]):
        generate_aion_prediction_embeddings()
        cache_volume.commit()


@app.local_entrypoint()
def main() -> None:
    observed_grams.remote()
    aion_prediction_embeddings.remote()
