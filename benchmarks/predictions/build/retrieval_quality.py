import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from aion.fourm.modality_info import MODALITY_INFO
from tqdm import tqdm

from alphauniverse import config
from alphauniverse.config import (
    AION_EMBEDDING_DIM,
    DATASET_REVISION,
    GRAM_NAMES,
    IMAGE_MODES,
    SEED,
    SPECTRUM_MODES,
    STORE_COLUMNS,
    TOKEN_EMBEDDING_RANK,
    TOKEN_GRAMS,
    WIDTHS,
    device,
    galaxy_count,
)
from alphauniverse.encoding import store as encoding
from alphauniverse.encoding.build import encode
from alphauniverse.encoding.store import ENCODED_STORE, TOKENS_STORE
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.build import aion_predictions, grams
from alphauniverse.predictions.build import predictions as predictions_module
from benchmarks.artifacts import arrays, benchmark_artifact, gram_rows
from benchmarks.common import COMBINED, environment, git, memory, standardized
from benchmarks.predictions.build import observed_grams

REPORT = Path("docs/benchmarks/retrieval_quality.json")
SAMPLE = 512
BATCH = 256
CHUNK = 128
RANKS = tuple(TOKEN_EMBEDDING_RANK // 4**quarterings for quarterings in (2, 1, 0))
TESTS = {
    "full_context": (("ls",), STORE_COLUMNS),
    "ls_alone": (("ls", "hsc"), ("ls",)),
    "hsc_alone": (("ls", "hsc"), ("hsc",)),
    "desi_alone": (("desi", "sdss"), ("desi",)),
    "sdss_alone": (("desi", "sdss"), ("sdss",)),
    "hidden_spectrum": (("desi",), ("ls", "hsc", "sdss")),
}


def mean_embeddings(count: int) -> np.ndarray:
    sums = np.zeros((count, AION_EMBEDDING_DIM), dtype=np.float64)
    held = np.zeros(count, dtype=np.int64)
    for survey in STORE_COLUMNS:
        column = ENCODED_STORE.cells(survey)
        for start in range(0, len(column), CHUNK):
            stored = column.slice(start, CHUNK).combine_chunks()
            valid = stored.is_valid()
            cells = stored.filter(valid)
            offsets = np.asarray(cells.offsets, dtype=np.intp)
            values = np.asarray(cells.flatten().flatten(), dtype=np.float32).reshape(
                -1, AION_EMBEDDING_DIM
            )
            galaxies = start + np.flatnonzero(valid.to_numpy(zero_copy_only=False))
            sums[galaxies] += np.add.reduceat(values, (offsets - offsets[0])[:-1])
            held[galaxies] += np.diff(offsets)
    return (sums / held[:, None]).astype(dtype=np.float32)


def chosen(required: tuple[str, ...]) -> np.ndarray:
    galaxies = np.flatnonzero(
        np.logical_and.reduce([encoding.observed(survey) for survey in required])
    )
    rng = np.random.default_rng(SEED)
    return np.sort(rng.choice(galaxies, min(SAMPLE, len(galaxies)), replace=False))


def encoded(
    galaxies: np.ndarray, kept: tuple[str, ...]
) -> tuple[predictions.PredictionRows, torch.Tensor]:
    hidden = dict.fromkeys(column for column in STORE_COLUMNS if column not in kept)
    records, means = [], []
    table = pa.table(
        {"galaxy": TOKENS_STORE.object_ids()}
        | {column: TOKENS_STORE.cells(column) for column in STORE_COLUMNS}
    )
    for row in tqdm(table.take(galaxies).to_pylist(), desc="encode"):
        context, mask, _ = encode.context(predictions_module.inputs(row | hidden))
        means.append(context[0].float().mean(dim=0))
        predicted = predictions_module.decode(context, mask, predictions_module.TARGETS)
        records.append(
            predictions_module.record(
                row["galaxy"],
                predicted,
                {
                    survey: predictions.PREDICTIONS_STORE.basis(survey)
                    for survey in SPECTRUM_MODES.values()
                },
            )
        )
    return predictions.ArrowRows(predictions.prediction_batch(records)), torch.stack(
        means
    )


def reverse_rows(
    role: str, pairs: dict[str, torch.Tensor], galaxies: np.ndarray
) -> dict[str, torch.Tensor]:
    sources = torch.from_numpy(galaxies).to(device())
    found = {}
    for name, matrix in pairs.items():
        row = torch.from_numpy(gram_rows(f"{role}_gram_{name}", galaxies)).to(device())
        row[torch.arange(len(galaxies), device=device()), sources] = matrix.diagonal()
        found[name] = row
    return found


def stacked_of(
    table: predictions.PredictionRows,
    parts: Callable[[predictions.PredictionRows], tuple[np.ndarray, ...]],
) -> list[torch.Tensor]:
    return [torch.tensor(array, device=device()) for array in parts(table)]


def image_forms_of(survey: str, table: predictions.PredictionRows) -> grams.Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray, ...]:
        codes, probabilities, spread = predictions.query_image_tokens(
            rows, survey, slice(None)
        )
        return codes.astype(np.int64), probabilities, spread

    codes, probabilities, spread = stacked_of(table, parts)

    def dense(part: slice) -> torch.Tensor:
        tile = spread.new_zeros(
            (
                *spread[part].shape,
                grams.padded(MODALITY_INFO["tok_image"]["vocab_size"]),
            )
        )
        tile[..., : MODALITY_INFO["tok_image"]["vocab_size"]] = spread[part, :, None]
        return tile.scatter_(-1, codes[part], probabilities[part])

    return grams.Forms(dense, 0.0, grams.PROBABILITY_FLOOR, table.num_rows)


def spectrum_forms_of(survey: str, table: predictions.PredictionRows) -> grams.Forms:
    _, _, mean_square, projected_mean = predictions.basis()[survey]
    (coefficients,) = stacked_of(
        table,
        lambda rows: (
            predictions.spectrum_token_coefficients(rows, survey, slice(None))
            + projected_mean,
        ),
    )
    return grams.Forms(
        lambda part: coefficients[part],
        float(mean_square - projected_mean @ projected_mean),
        grams.SPECTRUM_TOKEN_FLOOR,
        table.num_rows,
    )


def table_forms_of(mode: str, table: predictions.PredictionRows) -> grams.Forms:
    def parts(rows: predictions.PredictionRows) -> tuple[np.ndarray]:
        values = rows.table_values(mode)
        padding = grams.padded(values.shape[-1]) - values.shape[-1]
        return (np.pad(values, ((0, 0), (0, 0), (0, padding))),)

    (values,) = stacked_of(table, parts)
    return grams.Forms(
        lambda part: values[part], 0.0, grams.PROBABILITY_FLOOR, table.num_rows
    )


def forms_of(mode: str, table: predictions.PredictionRows) -> grams.Forms:
    if mode in IMAGE_MODES:
        return image_forms_of(IMAGE_MODES[mode], table)
    if mode in SPECTRUM_MODES:
        return spectrum_forms_of(SPECTRUM_MODES[mode], table)
    return table_forms_of(mode, table)


def one_way_gram(
    mode: str, queries: grams.Forms, gallery: grams.Forms
) -> dict[str, torch.Tensor]:
    size = grams.ROWS // WIDTHS[mode]
    found = {
        name: torch.empty(queries.count, gallery.count, device=device())
        for name in TOKEN_GRAMS[mode]
    }
    for first in range(0, queries.count, size):
        rows = slice(first, first + size)
        left = queries.dense(rows)
        for second in range(0, gallery.count, size):
            columns = slice(second, second + size)
            same, forward, _ = grams.scores(left, gallery.dense(columns), gallery)
            for matrix, direct in zip(found.values(), (same, forward)):
                matrix[rows, columns] = direct
    return found


def token_rows(
    tests: dict[str, predictions.PredictionRows], galaxies: dict[str, np.ndarray]
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    found = {test: {"exact": {}, "reverse": {}} for test in tests}
    stored = {
        test: predictions.PREDICTIONS_STORE.take(galaxies[test]) for test in tests
    }
    for mode in TOKEN_GRAMS:
        gallery = grams.forms(mode)
        for test, table in tests.items():
            queries = forms_of(mode, table)
            found[test]["exact"] |= one_way_gram(mode, queries, gallery)
            found[test]["reverse"] |= reverse_rows(
                "token",
                one_way_gram(mode, forms_of(mode, stored[test]), queries),
                galaxies[test],
            )
    return found


def aion_prediction_rows(
    tests: dict[str, predictions.PredictionRows], galaxies: dict[str, np.ndarray]
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    with np.load(benchmark_artifact("observed_reference")) as references:
        depths = {
            mode: torch.from_numpy(references[f"{mode}_depth"]).to(device())
            for mode in TOKEN_GRAMS
        }
    decoded = {}
    for test, table in tests.items():
        parts = [
            aion_predictions.aion_predictions(rows) for rows in table.to_batches(BATCH)
        ]
        decoded[test] = {
            mode: np.concatenate([part[mode] for part in parts]) for mode in parts[0]
        }
    found = {test: {"exact": {}, "reverse": {}} for test in tests}
    for mode in TOKEN_GRAMS:
        everyone = torch.tensor(
            config.tensor(predictions.aion_predictions(mode)), device=device()
        ).flatten(1)
        for test in tests:
            queries = torch.from_numpy(decoded[test][mode]).to(device()).flatten(1)
            stored = everyone[torch.from_numpy(galaxies[test]).to(device())]
            found[test]["exact"] |= aion_prediction_scores(
                queries, depths[mode], mode, everyone
            )
            found[test]["reverse"] |= reverse_rows(
                "aion_prediction",
                aion_prediction_scores(stored, depths[mode], mode, queries),
                galaxies[test],
            )
    return found


def aion_prediction_scores(
    left: torch.Tensor, depth: torch.Tensor, mode: str, right: torch.Tensor
) -> dict[str, torch.Tensor]:
    return {
        name: matrix.float()
        for name, matrix in observed_grams.aion_prediction_grams(
            left, depth, mode, right
        ).items()
    }


def embedded(role: str) -> dict[str, dict[str, torch.Tensor]]:
    found = {}
    for name in GRAM_NAMES:
        stored = arrays(f"{role}_{name}")
        found[name] = {
            part: torch.from_numpy(stored[part]).to(device())
            for part in ("galleries", "offsets", "singular_values")
        }
    return found


def query_vectors(rows: torch.Tensor, found: dict[str, torch.Tensor]) -> torch.Tensor:
    offsets, galleries = found["offsets"], found["galleries"]
    matrix = rows - rows.mean(dim=1, keepdim=True) - offsets + offsets.mean()
    singular_values = found["singular_values"][: galleries.shape[1]].to(galleries)
    return matrix @ (galleries / singular_values)


def ranks(scores: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
    own = scores.gather(1, sources[:, None])
    return (scores > own).sum(dim=1) + ((scores == own).sum(dim=1) + 1) / 2


def recall(found: torch.Tensor) -> dict[str, float]:
    return {
        "r1": round(float((found <= 1).double().mean()), 4),
        "r10": round(float((found <= 10).double().mean()), 4),
        "median": float(found.double().median()),
    }


def family(
    found: dict[str, dict[str, torch.Tensor]],
    rows: dict[str, dict[str, torch.Tensor]],
    sources: torch.Tensor,
) -> dict[str, Any]:
    vectors = {
        name: query_vectors(row, found[name]) for name, row in rows["exact"].items()
    }
    scored = rows | {
        rank: {
            name: vectors[name][:, :rank] @ found[name]["galleries"][:, :rank].T
            + found[name]["offsets"]
            for name in vectors
        }
        for rank in RANKS
    }
    return {
        version: {
            "blocks": {
                name: recall(ranks(row, sources)) for name, row in blocks.items()
            },
            "combined": {
                combination: recall(
                    ranks(sum(standardized(blocks[name]) for name in names), sources)
                )
                for combination, names in COMBINED.items()
            },
        }
        for version, blocks in scored.items()
    }


def measure() -> dict[str, Any]:
    galaxies = {test: chosen(required) for test, (required, _) in TESTS.items()}
    tests, means = {}, {}
    for test, (_, kept) in TESTS.items():
        tests[test], means[test] = encoded(galaxies[test], kept)
    rows = {
        "token": token_rows(tests, galaxies),
        "aion_prediction": aion_prediction_rows(tests, galaxies),
    }
    stored = {role: embedded(f"{role}_embedding") for role in rows}
    gallery = mean_embeddings(galaxy_count())
    aion = torch.nn.functional.normalize(torch.from_numpy(gallery).to(device()), dim=1)
    report = {}
    for test in tests:
        sources = torch.from_numpy(galaxies[test]).to(device())
        twins = torch.nn.functional.normalize(means[test], dim=1)
        reverse = aion[sources] @ aion.T
        reverse[torch.arange(len(sources), device=device()), sources] = (
            aion[sources] * twins
        ).sum(dim=1)
        report[test] = {
            "galaxies": len(galaxies[test]),
            "kept": TESTS[test][1],
            "aion": {
                "exact": recall(ranks(twins @ aion.T, sources)),
                "reverse": recall(ranks(reverse, sources)),
            },
        } | {role: family(stored[role], rows[role][test], sources) for role in rows}
    return {
        "environment": environment(),
        "device": torch.cuda.get_device_name(),
        "galaxies": predictions.PREDICTIONS_STORE.count(),
        "ranks": RANKS,
        "tests": report,
        "memory": memory(),
    }


def main() -> None:
    observed_grams.observed_grams()
    report = {
        "commit": git("describe", "--always", "--dirty"),
        "revision": DATASET_REVISION,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        **measure(),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
