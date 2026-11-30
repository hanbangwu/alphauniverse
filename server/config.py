import os
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import pyarrow as pa
from aion.fourm.modality_info import MODALITY_INFO

from alphauniverse.config import (
    AION_SPECTRUM_PIXEL,
    BUILD_DIR,
    DATASET_DESI_SUFFIX,
    DATASET_HSC_SUFFIX,
    DATASET_LS_SUFFIX,
    DATASET_SDSS_SUFFIX,
    REDSHIFT,
    TokenMode,
)

SERVER_DIR = Path(os.environ.get("ALPHAUNIVERSE_SERVER_DIR", BUILD_DIR))

AION_SPECTRUM_TOKEN_WIDTH = 32 * AION_SPECTRUM_PIXEL
SPECTRUM_SMOOTHING_SIGMA = 2
SPECTRUM_SURVEY = "desi"
IMAGE_GRID = (
    MODALITY_INFO["tok_image"]["input_size"] // MODALITY_INFO["tok_image"]["patch_size"]
)
REDSHIFT_TABLE_VALUE = 0
FIRST_LS_TABLE_VALUE = REDSHIFT_TABLE_VALUE + 1
CENTRAL = (0.16, 0.84)

Catalog = Literal["ls", "hsc", "desi", "sdss"]
CATALOGS: dict[str, Catalog] = {
    DATASET_LS_SUFFIX: "ls",
    DATASET_HSC_SUFFIX: "hsc",
    DATASET_DESI_SUFFIX: "desi",
    DATASET_SDSS_SUFFIX: "sdss",
}

MAPS: dict[str, frozenset[str]] = {
    "same_place": frozenset(),
    "any_position": frozenset(get_args(TokenMode)),
}
Projection = Literal[*MAPS, "mean", "full"]

LS_PROPERTIES = ("radius", "r_magnitude", "axis_ratio")
SPECTRAL_PROPERTIES = ("halpha_ew", "dn4000")
PROBED = (*LS_PROPERTIES, *SPECTRAL_PROPERTIES)
PROPERTIES = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        *(
            pa.field(f"{label}_{part}", pa.float32())
            for label in (REDSHIFT, *PROBED)
            for part in ("measured", "predicted", "width")
        ),
        pa.field("g_r", pa.float32()),
    ]
)

POINTS = pa.schema(
    [
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("x", pa.float32(), nullable=False),
        pa.field("y", pa.float32(), nullable=False),
    ]
)

SERVER_ARTIFACTS: dict[str, str] = {
    "mean_points": "parquet",
    "full_points": "parquet",
    "parametric_umap": "pt",
    "properties": "parquet",
    **{f"{name}_points": "parquet" for name in MAPS},
}


def server_artifact(role: str) -> Path:
    return SERVER_DIR / f"{role}.{SERVER_ARTIFACTS[role]}"


def points(object_ids: pa.Array, coordinates: np.ndarray) -> pa.Table:
    return pa.table(
        {
            "object_id": object_ids,
            "x": coordinates[:, 0],
            "y": coordinates[:, 1],
        },
        schema=POINTS,
    )
