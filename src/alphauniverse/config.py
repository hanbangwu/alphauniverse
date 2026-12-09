from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, get_args

import lance
import numpy as np
import pyarrow as pa
from aion.fourm.modality_info import MODALITY_INFO
from aion.modalities import (
    HSCAG,
    HSCAI,
    HSCAR,
    HSCAY,
    HSCAZ,
    DESISpectrum,
    HSCImage,
    HSCMagG,
    HSCMagI,
    HSCMagR,
    HSCMagY,
    HSCMagZ,
    HSCShape11,
    HSCShape12,
    HSCShape22,
    LegacySurveyEBV,
    LegacySurveyFluxG,
    LegacySurveyFluxI,
    LegacySurveyFluxR,
    LegacySurveyFluxW1,
    LegacySurveyFluxW2,
    LegacySurveyFluxW3,
    LegacySurveyFluxW4,
    LegacySurveyFluxZ,
    LegacySurveyImage,
    LegacySurveyShapeE1,
    LegacySurveyShapeE2,
    LegacySurveyShapeR,
    SDSSSpectrum,
    Z,
)
from annotated_types import Predicate
from lance.fragment import FragmentMetadata, write_fragments
from pydantic import Field
from safetensors.numpy import load_file, save_file

if TYPE_CHECKING:
    import torch


@cache
def device() -> torch.device:
    import torch

    return torch.accelerator.current_accelerator(check_available=True) or torch.device(
        "cpu"
    )


DATASET_AUTHOR = "hanbangwu"
DATASET_NAME = "alphauniverse-cosmos"
DATASET_REVISION = "e250e43c35e63523ee3940c9543302c29ca56437"
DATASET_LS_SUFFIX = "-mmu_legacysurvey_dr10_south_21"
DATASET_HSC_SUFFIX = "-mmu_hsc_pdr3_dud_22.5"
DATASET_DESI_SUFFIX = "-mmu_desi_edr_sv3"
DATASET_SDSS_SUFFIX = "-mmu_sdss_sdss"
OBJECT_ID = f"object_id{DATASET_LS_SUFFIX}"
LS_ZERO_POINT = 22.5
HSC_ZERO_POINT = 27.0

AION_SPECTRUM_ORIGIN = 3500.0
AION_SPECTRUM_PIXEL = 0.8
AION_SPECTRUM_GRID = AION_SPECTRUM_ORIGIN + AION_SPECTRUM_PIXEL * np.arange(8704)

AION_EMBEDDING_DIM = 768


SpectrumSurvey = Literal["desi", "sdss"]
ImageSurvey = Literal["ls", "hsc"]
TOKEN_SURVEYS: dict[str, str] = {
    "ls": f"image{DATASET_LS_SUFFIX}",
    "hsc": f"image{DATASET_HSC_SUFFIX}",
    "desi": f"spectrum{DATASET_DESI_SUFFIX}",
    "sdss": f"spectrum{DATASET_SDSS_SUFFIX}",
}
LS_BANDS = ("DES-G", "DES-R", "DES-I", "DES-Z")
HSC_BANDS = ("HSC-G", "HSC-R", "HSC-I", "HSC-Z", "HSC-Y")
LS_TABLE_COLUMNS = tuple(
    f"{name}{DATASET_LS_SUFFIX}"
    for name in (
        "EBV",
        "FLUX_G",
        "FLUX_R",
        "FLUX_I",
        "FLUX_Z",
        "FLUX_W1",
        "FLUX_W2",
        "FLUX_W3",
        "FLUX_W4",
        "SHAPE_R",
        "SHAPE_E1",
        "SHAPE_E2",
    )
)
HSC_TABLE_COLUMNS = tuple(
    f"{name}{DATASET_HSC_SUFFIX}"
    for name in (
        "a_g",
        "a_r",
        "a_i",
        "a_z",
        "a_y",
        "g_cmodel_mag",
        "r_cmodel_mag",
        "i_cmodel_mag",
        "z_cmodel_mag",
        "y_cmodel_mag",
        "i_sdssshape_shape11",
        "i_sdssshape_shape22",
        "i_sdssshape_shape12",
    )
)
LS_TABLE_VALUES = tuple(
    zip(
        (
            LegacySurveyEBV,
            LegacySurveyFluxG,
            LegacySurveyFluxR,
            LegacySurveyFluxI,
            LegacySurveyFluxZ,
            LegacySurveyFluxW1,
            LegacySurveyFluxW2,
            LegacySurveyFluxW3,
            LegacySurveyFluxW4,
            LegacySurveyShapeR,
            LegacySurveyShapeE1,
            LegacySurveyShapeE2,
        ),
        LS_TABLE_COLUMNS,
        strict=True,
    )
)

HSC_TABLE_VALUES = tuple(
    zip(
        (
            HSCAG,
            HSCAR,
            HSCAI,
            HSCAZ,
            HSCAY,
            HSCMagG,
            HSCMagR,
            HSCMagI,
            HSCMagZ,
            HSCMagY,
            HSCShape11,
            HSCShape22,
            HSCShape12,
        ),
        HSC_TABLE_COLUMNS,
        strict=True,
    )
)
TABLE_VALUE_COLUMNS = (*LS_TABLE_COLUMNS, *HSC_TABLE_COLUMNS)
N_TABLE_VALUES = len(TABLE_VALUE_COLUMNS) + 1

REDSHIFT = "redshift"
REDSHIFT_LIMIT = 6.0
REDSHIFT_COLUMNS: dict[SpectrumSurvey, tuple[str, str, str]] = {
    "desi": (
        f"Z{DATASET_DESI_SUFFIX}",
        f"ZERR{DATASET_DESI_SUFFIX}",
        f"ZWARN{DATASET_DESI_SUFFIX}",
    ),
    "sdss": (
        f"Z{DATASET_SDSS_SUFFIX}",
        f"Z_ERR{DATASET_SDSS_SUFFIX}",
        f"ZWARNING{DATASET_SDSS_SUFFIX}",
    ),
}
STORE_COLUMNS = (*TOKEN_SURVEYS, REDSHIFT)


WEMM = "tencent/WeMM-Embedding-9B"
WEMM_DIM = 1024
QUERY_PREFIX = "Search galaxy spectra, images and catalog measurements for: {}"
PLOT_INCHES = (16.8, 3.84)


STORES = ("encoded", "tokens")


def store_schema(role: str) -> pa.Schema:
    cell = (
        pa.list_(pa.uint32())
        if role == "tokens"
        else pa.list_(pa.list_(pa.float16(), AION_EMBEDDING_DIM))
    )
    return pa.schema(
        [pa.field("object_id", pa.string(), nullable=False)]
        + [pa.field(survey, cell) for survey in STORE_COLUMNS]
    )


TEXT_VIEWS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("view_type", pa.int8()),
        pa.field("embedding", pa.list_(pa.float16(), WEMM_DIM)),
    ]
)

TOP_CODES = 64
KEPT = 16
PROBABILITY_FLOOR = float(np.finfo(np.float32).tiny)
SPECTRUM_TOKEN_FLOOR = 0.1 / MODALITY_INFO["tok_spectrum_desi"]["vocab_size"]
SALIENCY_SAMPLE = 512
SPECTRUM_TOKEN_RANK = 256
IMAGE_MODES = {f"{survey}_image": survey for survey in get_args(ImageSurvey)}
SPECTRUM_MODES = {f"{survey}_spectrum": survey for survey in get_args(SpectrumSurvey)}
TokenMode = Literal[*IMAGE_MODES, *SPECTRUM_MODES]
TABLE_MODES = {REDSHIFT: (REDSHIFT, 1, MODALITY_INFO["tok_z"]["vocab_size"])} | {
    f"{survey}_table": (
        f"{survey}_table_values",
        len(columns),
        MODALITY_INFO["tok_spectrum_desi"]["vocab_size"],
    )
    for survey, columns in (("ls", LS_TABLE_COLUMNS), ("hsc", HSC_TABLE_COLUMNS))
}
MODE_SURVEYS = (
    IMAGE_MODES
    | SPECTRUM_MODES
    | {f"{survey}_table": survey for survey in get_args(ImageSurvey)}
    | {REDSHIFT: REDSHIFT}
)
OBSERVATIONS = {
    "ls": "Legacy Survey match",
    "hsc": "HSC match",
    "desi": "DESI spectrum",
    "sdss": "SDSS spectrum",
    REDSHIFT: "usable redshift",
}

MODES = (*IMAGE_MODES, *SPECTRUM_MODES, *TABLE_MODES)
WIDTHS = (
    dict.fromkeys(IMAGE_MODES, LegacySurveyImage.num_tokens)
    | dict.fromkeys(SPECTRUM_MODES, DESISpectrum.num_tokens - 1)
    | {mode: count for mode, (_, count, _) in TABLE_MODES.items()}
)
VIEW_KINDS = ("observed", "aion_prediction", "sample")
VIEW_COMBINATIONS = {
    "images": tuple(IMAGE_MODES),
    "spectra": tuple(SPECTRUM_MODES),
    "catalogs": tuple(TABLE_MODES),
    "image_and_spectrum": ("ls_image", "desi_spectrum"),
    "everything": MODES,
}
VIEW_TYPES = (
    *((kind, mode) for mode in MODES for kind in VIEW_KINDS),
    *(("combination", name) for name in VIEW_COMBINATIONS),
)
TEXT_RANK = 128
TEXT_CONDITION = 256
VIEWS_PER_PART = 4_000
PARTS_PER_ROUND = 10
TEXT_VIEW_PARTS = 200
PROTOTYPE_HELD_OUT = np.concatenate(
    [
        [110, 301, 319, 830, 1003, 1365, 1413, 1492, 1561, 1653, 1655, 1656, 1790],
        [1843, 1918, 1988, 1989, 1991, 2006, 2026, 2027, 2092, 2173, 2219, 2247, 2414],
        [2481, 2725, 2726, 2863, 2918, 3095, 3166, 3221, 3286, 3333, 3923, 3955, 3962],
        [3965, 4093, 4102, 4459, 4670, 4891, 4926, 5026, 5091, 5179, 5238, 5245, 5287],
        [5371, 5467, 5643, 5670, 5678, 5710, 5932, 6313, 6319, 6694, 6705, 7134, 7139],
        [7184, 7190, 7493, 7520, 7650, 7666, 7810, 7896, 7938, 7983, 8081, 8087, 8123],
        [8226, 8384, 8414, 8494, 8517, 8680, 9305, 9452, 9679, 9701, 9938, 10004],
        [10097, 10104, 10469, 10474, 10602, 10716, 10721, 10745, 10942, 11218, 11581],
        [12137, 12230, 12576, 12628, 12641, 12660, 12689, 12846, 12916, 12970, 13105],
        [13190, 13455, 13471, 13540, 13545, 13592, 13989, 14103, 14113, 14268, 14308],
        [14381, 14383, 14631, 14680, 14733, 14908, 15169, 15304, 15307, 15598, 15614],
        [15768, 16021, 16075, 16236, 16304, 16464, 16928, 17239, 17243],
    ]
)

ModeName = Literal[*MODES]
TOKEN_GRAMS = {
    mode: (mode, f"{mode}_anywhere") if mode in get_args(TokenMode) else (mode,)
    for mode in MODES
}
GRAM_NAMES = tuple(name for names in TOKEN_GRAMS.values() for name in names)
TOKEN_EMBEDDING_RANK = 1024
SEARCH_RANK = 256
AION_MODALITIES: dict[str, tuple[str, ...]] = {
    "ls_image": (LegacySurveyImage.token_key,),
    "hsc_image": (HSCImage.token_key,),
    "desi_spectrum": (DESISpectrum.token_key,),
    "sdss_spectrum": (SDSSSpectrum.token_key,),
    REDSHIFT: (Z.token_key,),
    "ls_table": tuple(modality.token_key for modality, _ in LS_TABLE_VALUES),
    "hsc_table": tuple(modality.token_key for modality, _ in HSC_TABLE_VALUES),
}
INDEX_REPOSITORY = "hanbangwu/alphauniverse"
INDEX_REVISION = "246db880706381e3123eb6364fa103f14f59c99e"
PROBED_CLUSTERS = 16

ARTIFACTS: dict[str, str] = {
    "encoded": "lance",
    "tokens": "lance",
    "text_views": "lance",
    "text_views_held_out": "lance",
    "text_bases": "safetensors",
    "text_regression": "safetensors",
    "text_vectors": "lance",
    "text_query_mean": "safetensors",
    "probabilities": "lance",
    "probability_basis": "safetensors",
    **{f"token_gram_{name}": "safetensors" for name in GRAM_NAMES},
    **{f"token_embedding_{name}": "safetensors" for name in GRAM_NAMES},
    **{f"aion_prediction_{mode}": "lance" for mode in MODES},
    "joint_embedding": "lance",
    "slot_master_menu": "safetensors",
    **{
        f"{index}_menus_{key}": "lance"
        for index in ("slot", "whole_mode")
        for keys in AION_MODALITIES.values()
        for key in keys
    },
    "whole_mode_master_menu": "safetensors",
}

PREDICTION_BATCH = 256
FRAGMENT_BYTES = 1 << 30
PREDICTIONS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field(
            REDSHIFT, pa.list_(pa.float32(), MODALITY_INFO["tok_z"]["vocab_size"])
        ),
    ]
    + [
        field
        for survey, columns in (("ls", LS_TABLE_COLUMNS), ("hsc", HSC_TABLE_COLUMNS))
        for field in (
            pa.field(
                f"{survey}_codes",
                pa.list_(pa.uint16(), LegacySurveyImage.num_tokens * KEPT),
            ),
            pa.field(
                f"{survey}_probabilities",
                pa.list_(pa.float32(), LegacySurveyImage.num_tokens * KEPT),
            ),
            pa.field(
                f"{survey}_rest", pa.list_(pa.float32(), LegacySurveyImage.num_tokens)
            ),
            pa.field(
                f"{survey}_query_codes",
                pa.list_(
                    pa.uint16(), LegacySurveyImage.num_tokens * (TOP_CODES - KEPT)
                ),
            ),
            pa.field(
                f"{survey}_query_probabilities",
                pa.list_(
                    pa.float16(), LegacySurveyImage.num_tokens * (TOP_CODES - KEPT)
                ),
            ),
            pa.field(
                f"{survey}_tails", pa.list_(pa.float32(), LegacySurveyImage.num_tokens)
            ),
            pa.field(
                f"{survey}_table_values",
                pa.list_(
                    pa.float32(),
                    len(columns) * MODALITY_INFO["tok_spectrum_desi"]["vocab_size"],
                ),
            ),
        )
    ]
    + [
        field
        for survey in get_args(SpectrumSurvey)
        for field in (
            pa.field(
                f"{survey}_coefficients",
                pa.list_(
                    pa.uint8(), (DESISpectrum.num_tokens - 1) * SPECTRUM_TOKEN_RANK
                ),
            ),
            pa.field(
                f"{survey}_offsets", pa.list_(pa.float32(), DESISpectrum.num_tokens - 1)
            ),
            pa.field(
                f"{survey}_steps", pa.list_(pa.float32(), DESISpectrum.num_tokens - 1)
            ),
        )
    ]
)


BUILD_DIR = Path(os.environ.get("ALPHAUNIVERSE_DATA_DIR", "artifacts"))


def artifact(role: str) -> Path:
    return BUILD_DIR / f"{role}.{ARTIFACTS[role]}"


def tensor_array(values: np.ndarray) -> pa.Array:
    found = pa.array(values.reshape(-1))
    for size in reversed(values.shape[1:]):
        found = pa.FixedSizeListArray.from_arrays(found, size)
    return found


def tensor(column: pa.ChunkedArray) -> np.ndarray:
    return column.combine_chunks().to_tensor().to_numpy()


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """Write to a hidden sibling, which replaces ``path`` once written in full."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}")
    shutil.rmtree(temporary, ignore_errors=True)
    yield temporary
    shutil.rmtree(path, ignore_errors=True)
    temporary.replace(path)


def stored(role: str) -> bool:
    return artifact(role).exists()


def stored_table(role: str) -> lance.LanceDataset:
    return lance.dataset(artifact(role))


class FragmentWriter:
    """Writes batches as fragments of ``FRAGMENT_BYTES`` or more, committed together on exit."""

    def __init__(self, path: Path, schema: pa.Schema) -> None:
        self.path, self.schema = path, schema
        self.batches: list[pa.RecordBatch] = []
        self.buffered = 0
        self.fragments: list[FragmentMetadata] = []

    def write_batch(self, batch: pa.RecordBatch) -> None:
        self.batches.append(batch)
        self.buffered += batch.nbytes
        if self.buffered >= FRAGMENT_BYTES:
            self.flush()

    def flush(self) -> None:
        if self.batches:
            table = pa.Table.from_batches(self.batches, self.schema)
            self.fragments += write_fragments(
                table, self.path, self.schema, mode="create"
            )
            self.batches, self.buffered = [], 0


@contextmanager
def table_writer(role: str, schema: pa.Schema) -> Iterator[FragmentWriter]:
    with replacing(artifact(role)) as temporary:
        writer = FragmentWriter(temporary, schema)
        yield writer
        writer.flush()
        lance.LanceDataset.commit(
            temporary, lance.LanceOperation.Overwrite(schema, writer.fragments)
        )


def save_table(role: str, table: pa.Table | pa.RecordBatchReader) -> None:
    with replacing(artifact(role)) as temporary:
        lance.write_dataset(table, temporary)


def load_arrays(role: str) -> dict[str, np.ndarray]:
    return load_file(artifact(role))


def save_arrays(role: str, arrays: dict[str, np.ndarray]) -> None:
    with replacing(artifact(role)) as path:
        save_file(
            {name: np.ascontiguousarray(value) for name, value in arrays.items()}, path
        )


def galaxy_count() -> int:
    from alphauniverse.encoding.store import TOKENS_STORE

    return TOKENS_STORE.count()


GalaxyIndex = Annotated[
    int, Field(ge=0), Predicate(lambda galaxy: galaxy < galaxy_count())
]


WANDB_ENTITY = "aistrophysics"
WANDB_PROJECT = "alphaUniverse"
WANDB_MODE = os.environ.get(
    "WANDB_MODE", "online" if os.environ.get("WANDB_API_KEY") else "disabled"
)

SEED = 42
