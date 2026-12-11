import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path

from datasets import Dataset
from huggingface_hub import HfApi

from alphauniverse.config import AION_MODALITIES, MODES, STORES, TEXT_MENUS
from alphauniverse.encoding.artifacts.encode import generate_embeddings
from alphauniverse.encoding.store import CellFiles, Cells
from alphauniverse.predictions.artifacts.aion_predictions import (
    generate_aion_predictions,
)
from alphauniverse.predictions.artifacts.predictions import generate_predictions
from alphauniverse.predictions.store import (
    AionPredictionFiles,
    AionPredictions,
    PredictionFiles,
    Predictions,
)
from alphauniverse.search.artifacts.slot_index import generate_slot_index
from alphauniverse.search.artifacts.whole_mode_index import generate_whole_mode_index
from alphauniverse.search.store import (
    SLOT_MENU,
    TEXT_MENU,
    WHOLE_MODE_MENU,
    IndexFiles,
    VectorIndex,
)
from alphauniverse.source import source_dataset
from alphauniverse.text_search.artifacts.text_index import generate_text_index
from alphauniverse.text_search.artifacts.text_projector import (
    TextProjectorFiles,
    TextProjectorWeights,
    train_text_projector,
)
from alphauniverse.text_search.artifacts.text_views import TextViewFiles, TextViews


@dataclass(frozen=True)
class Build:
    """Every data product a build writes, each through its store, and the
    dataset they are built from."""

    tokens: Cells
    encoded: Cells
    predictions: Predictions
    aion_predictions: AionPredictions
    text_views: TextViews
    text_projector: TextProjectorWeights
    slot_index: VectorIndex
    whole_mode_index: VectorIndex
    text_index: VectorIndex
    source: Dataset


def local_build(root: str, source: Dataset) -> Build:
    """The products written under the local directory ``root``, built from ``source``."""
    return Build(
        CellFiles(root, "tokens"),
        CellFiles(root, "encoded"),
        PredictionFiles(root),
        AionPredictionFiles(root),
        TextViewFiles(root),
        TextProjectorFiles(root),
        IndexFiles(root, "slot", SLOT_MENU),
        IndexFiles(root, "whole_mode", WHOLE_MODE_MENU),
        IndexFiles(root, "text", TEXT_MENU),
        source,
    )


STEPS = {
    generate_embeddings: STORES,
    generate_predictions: ("probabilities", "probability_basis"),
    generate_aion_predictions: tuple(f"aion_prediction_{mode}" for mode in MODES),
    **{
        step: (
            f"{index}_master_menu",
            *(
                f"{index}_menus_{key}"
                for keys in AION_MODALITIES.values()
                for key in keys
            ),
        )
        for step, index in (
            (generate_slot_index, "slot"),
            (generate_whole_mode_index, "whole_mode"),
        )
    },
    train_text_projector: ("text_views", "text_views_held_out", "text_projector"),
    generate_text_index: ("text_master_menu", f"text_menus_{TEXT_MENUS}"),
}


def build(
    output_dir: Path,
    source: str,
    source_revision: str | None = None,
    upload_to: str | None = None,
    fresh: bool = False,
) -> None:
    """Build every data product into ``output_dir``, and optionally upload them.

    Runs every step, in order, on the machine it is called on; the AION steps
    need a GPU. Each product appears under its name only once written in full.

    Parameters
    ----------
    output_dir : pathlib.Path
        Local directory to write the products to. It must be empty or missing.
    source : str
        Hugging Face dataset repository to build from.
    source_revision : str, optional
        Revision of ``source``. Without it, its latest.
    upload_to : str, optional
        Hugging Face dataset repository to upload ``output_dir`` to in one
        commit, creating it if missing. The upload needs a token with write
        access, from ``HF_TOKEN`` or ``hf auth login``.
    fresh : bool
        Empty ``output_dir`` first.
    """
    if fresh:
        shutil.rmtree(output_dir, ignore_errors=True)
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty; pass fresh to empty it")
    products = local_build(str(output_dir), source_dataset(source, source_revision))
    for step in STEPS:
        step(products)
    if upload_to is None:
        return
    api = HfApi()
    api.create_repo(upload_to, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=upload_to,
        repo_type="dataset",
        folder_path=output_dir,
        commit_message=f"Build from {source}@{source_revision or 'latest'}",
    )


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build every data product.")
    parser.add_argument("output_dir", type=Path, help="local directory to write to")
    parser.add_argument("source", help="dataset to build from")
    parser.add_argument("--source-revision", help="revision of the source dataset")
    parser.add_argument("--upload-to", help="dataset repository to upload to")
    parser.add_argument(
        "--fresh", action="store_true", help="empty the output directory first"
    )
    parsed = parser.parse_args(arguments)
    build(
        parsed.output_dir,
        parsed.source,
        parsed.source_revision,
        parsed.upload_to,
        parsed.fresh,
    )


if __name__ == "__main__":
    main()
