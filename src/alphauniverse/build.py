import shutil
from pathlib import Path

from huggingface_hub import HfApi

from alphauniverse import config
from alphauniverse.config import (
    DATASET_AUTHOR,
    DATASET_NAME,
    DATASET_REVISION,
    GRAM_NAMES,
    MODES,
    STORES,
    artifact,
)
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

STEPS = {
    generate_embeddings: STORES,
    generate_predictions: ("probabilities", "probability_basis"),
    generate_token_grams: tuple(f"token_gram_{name}" for name in GRAM_NAMES),
    generate_token_embeddings: tuple(
        f"token_{kind}_{name}"
        for kind in ("embedding", "search")
        for name in GRAM_NAMES
    ),
    generate_joint_embedding: ("joint_embedding",),
    generate_aion_predictions: tuple(f"aion_prediction_{mode}" for mode in MODES),
    train_text_regression: (
        "text_views",
        "text_views_held_out",
        "text_regression",
        "text_bases",
    ),
    generate_text_vectors: ("text_vectors", "text_query_mean"),
}


def build(directory: Path, repository: str | None = None, fresh: bool = False) -> None:
    """Build every data product, and optionally upload them.

    Builds the products, in order, from the ``hanbangwu/alphauniverse-cosmos``
    dataset at its pinned revision into ``directory``, and reads earlier
    products from it. A step runs when any of its products is missing or an
    earlier step ran, so a stopped build resumes; each product appears under
    its name only once written in full. Runs on the machine it is called on;
    the AION steps need a GPU.

    Parameters
    ----------
    directory : pathlib.Path
        Directory to build into.
    repository : str, optional
        Hugging Face dataset repository, such as ``"hanbangwu/alphauniverse"``,
        to upload the directory to in one commit, creating it if missing. The
        upload needs a token with write access, from ``HF_TOKEN`` or
        ``hf auth login``. Without it, nothing is uploaded.
    fresh : bool
        Empty the directory first, so that every step runs. Otherwise, products
        built by older code are kept, and files no step writes stay and are
        uploaded too.
    """
    config.BUILD_DIR = directory
    if fresh:
        shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True, exist_ok=True)
    ran = False
    for step, roles in STEPS.items():
        if ran or not all(artifact(role).exists() for role in roles):
            step()
            ran = True
    if repository is None:
        return
    api = HfApi()
    api.create_repo(repository, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=repository,
        repo_type="dataset",
        folder_path=directory,
        commit_message=f"Build from {DATASET_AUTHOR}/{DATASET_NAME}@{DATASET_REVISION}",
    )
