import shutil

from huggingface_hub import HfApi

from alphauniverse import config
from alphauniverse.config import DATASET_AUTHOR, DATASET_NAME, DATASET_REVISION
from alphauniverse.encoding.build.encode import generate_embeddings
from alphauniverse.predictions.build.aion_predictions import generate_aion_predictions
from alphauniverse.predictions.build.embeddings import (
    generate_joint_embedding,
    generate_token_embeddings,
)
from alphauniverse.predictions.build.grams import generate_token_grams
from alphauniverse.predictions.build.predictions import generate_predictions
from alphauniverse.text_search.build.text_regression import (
    generate_text_vectors,
    train_text_regression,
)

STEPS = (
    generate_embeddings,
    generate_predictions,
    generate_token_grams,
    generate_token_embeddings,
    generate_joint_embedding,
    generate_aion_predictions,
    train_text_regression,
    generate_text_vectors,
)


def build(repository: str | None = None, fresh: bool = False) -> None:
    """Build every data product, and optionally upload them.

    Builds every product, in order, from the ``hanbangwu/alphauniverse-cosmos``
    dataset at its pinned revision into the directory named by
    ``ALPHAUNIVERSE_DATA_DIR``, ``artifacts`` by default, replacing the
    products already there. Runs on the machine it is called on; the AION steps
    need a GPU.

    Parameters
    ----------
    repository : str, optional
        Hugging Face dataset repository, such as ``"hanbangwu/alphauniverse"``,
        to upload the directory to in one commit, creating it if missing. The
        upload needs a token with write access, from ``HF_TOKEN`` or
        ``hf auth login``. Without it, nothing is uploaded.
    fresh : bool
        Empty the directory first. Otherwise, files no step writes stay and
        are uploaded too, and text views already written are kept.
    """
    if fresh:
        shutil.rmtree(config.BUILD_DIR, ignore_errors=True)
    config.BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for step in STEPS:
        step()
    if repository is None:
        return
    api = HfApi()
    api.create_repo(repository, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=repository,
        repo_type="dataset",
        folder_path=config.BUILD_DIR,
        commit_message=f"Build from {DATASET_AUTHOR}/{DATASET_NAME}@{DATASET_REVISION}",
    )
