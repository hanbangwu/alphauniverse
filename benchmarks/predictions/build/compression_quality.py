import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import torch
from scipy.stats import pearsonr, rankdata

from alphauniverse import config
from alphauniverse.config import (
    DATASET_REVISION,
    PROBABILITY_FLOOR,
    SEED,
    STORE_COLUMNS,
    galaxy_count,
)
from alphauniverse.encoding import store as encoding
from alphauniverse.encoding.store import TOKENS_STORE
from alphauniverse.predictions import store as predictions
from alphauniverse.predictions.build import predictions as predictions_module
from benchmarks.common import (
    environment,
    git,
    memory,
    observed_spectrum_tokens,
    redshifts,
    spectrum,
)
from benchmarks.predictions.build import compression

REPORT = Path("docs/benchmarks/compression_quality.json")
TOP = 10
WINDOW = 16
SLOT_CHUNK = 32

Mode = predictions_module.Mode
kind = compression.kind


def slot_count(mode: Mode) -> int:
    return len(mode.keys) * len(mode.positions)


def draw(sample: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    sdss = np.flatnonzero(encoding.observed("sdss"))
    chosen = rng.choice(sdss, min(len(sdss), sample // 2), replace=False)
    paired = np.flatnonzero(encoding.observed("hsc") | encoding.observed("desi"))
    paired = np.setdiff1d(paired, chosen)
    wanted = min(max(sample // 2 - len(chosen), 0), len(paired))
    chosen = np.concatenate((chosen, rng.choice(paired, wanted, replace=False)))
    rest = np.setdiff1d(np.arange(galaxy_count()), chosen)
    chosen = np.concatenate(
        (chosen, rng.choice(rest, sample - len(chosen), replace=False))
    )
    return np.sort(chosen)


def distributions(predicted: dict[str, np.ndarray], mode: Mode) -> np.ndarray:
    return np.concatenate([predicted[key] for key in mode.keys])


def predict(galaxies: np.ndarray, mode: Mode, hidden: bool = False) -> np.ndarray:
    rows = (
        pa.table({column: TOKENS_STORE.cells(column) for column in STORE_COLUMNS})
        .take(galaxies)
        .to_pylist()
    )
    found = np.empty(
        (len(galaxies), slot_count(mode), compression.vocabulary(mode)),
        dtype=np.float16 if kind(mode) == "image" else np.float32,
    )
    targets = {key: mode.positions for key in mode.keys}
    for position, row in enumerate(rows):
        context = predictions_module.inputs(row)
        if hidden:
            for key in mode.keys:
                context.pop(key, None)
        found[position] = distributions(
            predictions_module.predictions(context, targets), mode
        )
    return found


def selections(
    mode: Mode, galaxy: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    slots = slot_count(mode)
    if kind(mode) == "image":
        side = int(np.sqrt(slots))
        grid = np.arange(slots).reshape(side, side)
        blocks = {}
        for width in (4, 8):
            row, column = rng.integers(side - width + 1, size=2)
            blocks[width] = grid[row : row + width, column : column + width].ravel()
        return {
            "1": rng.choice(slots, 1),
            "16": blocks[4],
            "64": blocks[8],
            "all": np.arange(slots),
        }
    if kind(mode) == "spectrum":
        wavelength = (
            spectrum(galaxy, compression.survey(mode)).column("wavelength").to_numpy()
        )
        seen = observed_spectrum_tokens(wavelength)
        start = int(rng.integers(max(len(seen) - WINDOW, 0) + 1))
        return {
            "1": rng.choice(seen, 1),
            "16": seen[start : start + WINDOW],
            "all": seen,
        }
    if kind(mode) == "table":
        return {
            "1": rng.choice(slots, 1),
            "4": rng.choice(slots, 4, replace=False),
            "all": np.arange(slots),
        }
    return {"1": np.arange(slots)}


def chunks(
    gallery: np.ndarray, hidden: np.ndarray, device: torch.device
) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
    for start in range(0, gallery.shape[1], SLOT_CHUNK):
        part = slice(start, start + SLOT_CHUNK)
        yield (
            part,
            torch.from_numpy(gallery[:, part]).to(device),
            torch.from_numpy(hidden[:, part]).to(device),
        )


def exponentiated(log_probabilities: torch.Tensor) -> torch.Tensor:
    return log_probabilities.float().exp()


def shifted(log_probabilities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    largest = log_probabilities.float().amax(dim=-1, keepdim=True)
    return (log_probabilities.float() - largest).double().exp(), largest[..., 0].T


def log_products(
    form: torch.Tensor, decoded: torch.Tensor, unseen: torch.Tensor, minimum: float
) -> tuple[torch.Tensor, torch.Tensor]:
    form_values, form_largest = shifted(form)
    decoded_values, decoded_largest = shifted(decoded)
    unseen_values, unseen_largest = shifted(unseen)
    overlaps = torch.einsum("qsv,gsv->sqg", form_values, decoded_values)
    own = torch.einsum("qsv,qsv->sq", form_values, unseen_values)
    return (
        overlaps.clamp_min(minimum).log()
        + form_largest[:, :, None]
        + decoded_largest[:, None, :],
        own.clamp_min(minimum).log() + form_largest + unseen_largest,
    )


def products(
    form: torch.Tensor, decoded: torch.Tensor, unseen: torch.Tensor, minimum: float
) -> tuple[torch.Tensor, torch.Tensor]:
    overlaps = torch.einsum("qsv,gsv->sqg", form, decoded)
    own = torch.einsum("qsv,qsv->sq", form, unseen)
    return overlaps.clamp_min(minimum).log(), own.clamp_min(minimum).log()


class Overlaps(NamedTuple):
    found: torch.Tensor
    pairs: torch.Tensor
    crossed: torch.Tensor | None
    crossed_pairs: torch.Tensor | None
    bits: int


def log_overlaps(
    scheme: compression.Current | None,
    mode: Mode,
    gallery: np.ndarray,
    queries: np.ndarray,
    hidden: np.ndarray,
    device: torch.device,
    window: torch.Tensor | None = None,
) -> Overlaps:
    shape = (gallery.shape[1], len(queries))
    found = torch.empty(*shape, len(gallery), device=device)
    pairs = torch.empty(*shape, device=device)
    crossed = crossed_pairs = None
    if scheme is None and kind(mode) not in ("image", "spectrum"):
        overlap, minimum = log_products, torch.finfo(torch.float64).tiny
        exact = torch.Tensor.float
    else:
        overlap = products
        minimum = scheme.floor if scheme else PROBABILITY_FLOOR
        exact = exponentiated
    decode = scheme and scheme.decode
    query_decode = scheme and partial(scheme.decode, side="query")
    if window is not None:
        selected = [row.nonzero()[:, 0] for row in window]
        targets = anywhere_forms(scheme, gallery, queries, selected, device)
        crossed = torch.zeros(*shape, len(gallery), device=device)
        crossed_pairs = torch.zeros(*shape, device=device)
        for position, slots in enumerate(selected):
            crossed[slots, position] = -torch.inf
            crossed_pairs[slots, position] = -torch.inf
    bits = 0
    for part, rows, unseen in chunks(gallery, hidden, device):
        if scheme is None:
            decoded, decoded_unseen = exact(rows), exact(unseen)
            form = exact(rows[queries])
        else:
            stored = scheme.encode(rows)
            bits += scheme.bits(stored)
            decoded = decode(stored)
            decoded_unseen = decode(scheme.encode(unseen))
            form = query_decode(scheme.encode(rows[queries]))
        found[part], pairs[part] = overlap(form, decoded, decoded_unseen, minimum)
        if crossed is None:
            continue
        for position, (slots, target) in enumerate(zip(selected, targets, strict=True)):
            overlaps = torch.einsum("kv,gcv->kgc", target, decoded)
            crossed[slots, position] = torch.maximum(
                crossed[slots, position],
                overlaps.clamp_min(minimum).log().amax(dim=-1),
            )
            own = torch.einsum("kv,cv->kc", target, decoded_unseen[position])
            crossed_pairs[slots, position] = torch.maximum(
                crossed_pairs[slots, position],
                own.clamp_min(minimum).log().amax(dim=-1),
            )
    return Overlaps(found, pairs, crossed, crossed_pairs, bits)


def anywhere_forms(
    scheme: compression.Current | None,
    gallery: np.ndarray,
    queries: np.ndarray,
    selected: list[torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    rows = [
        torch.from_numpy(gallery[query][slots.cpu().numpy()]).to(device)[None]
        for query, slots in zip(queries, selected, strict=True)
    ]
    if scheme is None:
        return [exponentiated(own)[0] for own in rows]
    return [scheme.decode(scheme.encode(own), side="query")[0] for own in rows]


def spearman(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    first, second = (rankdata(part.cpu().numpy(), axis=-1) for part in (first, second))
    return torch.from_numpy(pearsonr(first, second, axis=-1).statistic)


def chosen(scores: torch.Tensor, top: int) -> torch.Tensor:
    mask = torch.zeros_like(scores, dtype=torch.bool)
    picked = scores.topk(min(top, scores.shape[-1]), dim=-1).indices
    return mask.scatter_(-1, picked, True)


def relevance(
    scores: torch.Tensor,
    others: torch.Tensor,
    redshift: torch.Tensor,
    own: torch.Tensor,
) -> torch.Tensor:
    gallery = redshift[others]
    ranked = scores.masked_fill(~torch.isfinite(gallery), -torch.inf)
    top = ranked.topk(min(TOP, ranked.shape[-1]), dim=-1).indices
    offsets = (gallery.gather(-1, top) - own[:, None]).abs() / (1 + own[:, None])
    return offsets.nanmedian(dim=-1).values


def summary(
    found: torch.Tensor,
    pairs: torch.Tensor,
    reference: torch.Tensor,
    reference_pairs: torch.Tensor,
    mask: torch.Tensor,
    positions: torch.Tensor,
    redshift: torch.Tensor,
) -> dict[str, Any]:
    weights = mask.float()
    scores = torch.einsum("sqg,qs->qg", found, weights)
    exact = torch.einsum("sqg,qs->qg", reference, weights)
    galaxies = scores.shape[-1]
    everyone = torch.arange(galaxies, device=scores.device).expand(len(positions), -1)
    others = everyone[everyone != positions[:, None]].reshape(len(positions), -1)
    scores, exact = scores.gather(-1, others), exact.gather(-1, others)
    correlation = spearman(scores, exact)
    unseen = torch.einsum("sq,qs->q", pairs, weights)
    unseen_exact = torch.einsum("sq,qs->q", reference_pairs, weights)
    shared = (chosen(scores, TOP) & chosen(exact, TOP)).sum(dim=-1)
    result = {
        "spearman_median": float(correlation.median()),
        "spearman_p5": float(correlation.quantile(0.05)),
        f"top{TOP}_median": float((shared / min(TOP, galaxies - 1)).median()),
        "identity": float((unseen > scores.amax(dim=-1)).float().mean()),
        "identity_exact": float((unseen_exact > exact.amax(dim=-1)).float().mean()),
        "relevance": None,
        "relevance_exact": None,
    }
    own = redshift[positions]
    known = torch.isfinite(own)
    if known.any():
        result["relevance"] = float(
            relevance(scores, others, redshift, own)[known].nanmedian()
        )
        result["relevance_exact"] = float(
            relevance(exact, others, redshift, own)[known].nanmedian()
        )
    return result


def measure(name: str, sample: int, queries: int) -> dict[str, Any]:
    mode = next(mode for mode in predictions_module.MODES if mode.name == name)
    device = config.device()
    galaxies = draw(sample)
    gallery = predict(galaxies, mode)
    seen = np.flatnonzero(encoding.observed(compression.survey(mode))[galaxies])
    rng = np.random.default_rng([SEED, predictions_module.MODES.index(mode)])
    picked = np.sort(rng.choice(seen, min(queries, len(seen)), replace=False))
    unseen = predict(galaxies[picked], mode, hidden=True)

    chosen_slots = [
        selections(mode, int(galaxies[position]), rng) for position in picked
    ]
    masks = {}
    for size in chosen_slots[0]:
        mask = torch.zeros(len(picked), slot_count(mode), dtype=torch.bool)
        for row, selection in enumerate(chosen_slots):
            mask[row, torch.from_numpy(np.asarray(selection[size]))] = True
        masks[size] = mask.to(device)
    positions = torch.from_numpy(picked).to(device)
    redshift = torch.from_numpy(redshifts()[galaxies]).float().to(device)

    basis = (
        [
            torch.from_numpy(array).to(device)
            for array in predictions.PREDICTIONS_STORE.basis(compression.survey(mode))
        ]
        if kind(mode) == "spectrum"
        else []
    )
    scheme = compression.Current(mode, *basis)
    window = masks["16"] if kind(mode) in ("image", "spectrum") else None
    reference = log_overlaps(None, mode, gallery, picked, unseen, device, window)
    stored = log_overlaps(scheme, mode, gallery, picked, unseen, device, window)
    sizes = {
        size: summary(
            stored.found,
            stored.pairs,
            reference.found,
            reference.pairs,
            mask,
            positions,
            redshift,
        )
        for size, mask in masks.items()
    }
    if window is not None:
        sizes["16 anywhere"] = summary(
            stored.crossed,
            stored.crossed_pairs,
            reference.crossed,
            reference.crossed_pairs,
            window,
            positions,
            redshift,
        )
    return {
        "galaxies": galaxy_count(),
        "sample": len(galaxies),
        "queries": len(picked),
        "bytes_per_galaxy": stored.bits / 8 / len(gallery),
        "sizes": sizes,
        "environment": environment(),
        "device": str(device),
        "memory": memory(),
    }


def main(sample: int, queries: int, modes: str) -> None:
    every = [mode.name for mode in predictions_module.MODES]
    names = list(dict.fromkeys(modes.split(","))) if modes else every
    if unknown := sorted(set(names) - set(every)):
        raise SystemExit(f"Unknown modes {unknown}; choose from {every}.")
    measured = [measure(name, sample, queries) for name in names]
    written = {
        "commit": git("describe", "--always", "--dirty"),
        "revision": DATASET_REVISION,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "modes": dict(zip(names, measured, strict=True)),
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(written, indent=2) + "\n")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--modes", default="")
    arguments = parser.parse_args()
    main(arguments.sample, arguments.queries, arguments.modes)
