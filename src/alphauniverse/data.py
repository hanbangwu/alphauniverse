import os
from dataclasses import dataclass
from functools import cache

from alphauniverse.encoding.store import CellFiles, Cells
from alphauniverse.predictions.store import (
    AionPredictionFiles,
    AionPredictions,
    PredictionFiles,
    Predictions,
)
from alphauniverse.search.store import (
    SLOT_MENU,
    WHOLE_MODE_MENU,
    IndexFiles,
    VectorIndex,
)
from alphauniverse.text_search.text_search import StoredTextVectors, TextVectorFiles


@dataclass(frozen=True)
class Data:
    """The data products the library reads at runtime, each through its store."""

    tokens: Cells
    predictions: Predictions
    aion_predictions: AionPredictions
    text_vectors: StoredTextVectors
    slot_index: VectorIndex
    whole_mode_index: VectorIndex


def hugging_face_root() -> str:
    """``ALPHAUNIVERSE_DATA`` at ``ALPHAUNIVERSE_DATA_REVISION``, its latest when unset."""
    root = f"hf://datasets/{os.environ['ALPHAUNIVERSE_DATA']}"
    revision = os.environ.get("ALPHAUNIVERSE_DATA_REVISION")
    return f"{root}@{revision}" if revision else root


@cache
def data() -> Data:
    """The runtime data products, read from :func:`hugging_face_root`."""
    root = hugging_face_root()
    return Data(
        CellFiles(root, "tokens"),
        PredictionFiles(root),
        AionPredictionFiles(root),
        TextVectorFiles(root),
        IndexFiles(root, "slot", SLOT_MENU),
        IndexFiles(root, "whole_mode", WHOLE_MODE_MENU),
    )
