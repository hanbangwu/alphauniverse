import shutil

from huggingface_hub import HfApi

from alphauniverse import config
from alphauniverse.config import (
    AION_MODALITIES,
    DATASET_AUTHOR,
    DATASET_NAME,
    DATASET_REVISION,
    GRAM_NAMES,
    MODES,
    STORES,
)
from alphauniverse.encoding.build.encode import generate_embeddings
from alphauniverse.predictions.build.aion_predictions import generate_aion_predictions
from alphauniverse.predictions.build.embeddings import (
    generate_joint_embedding,
    generate_token_embeddings,
)
from alphauniverse.predictions.build.grams import generate_token_grams
from alphauniverse.predictions.build.predictions import generate_predictions
from alphauniverse.search.build.slot_index import generate_slot_index
from alphauniverse.search.build.whole_mode_index import generate_whole_mode_index
from alphauniverse.text_search.build.text_regression import (
    generate_text_vectors,
    train_text_regression,
)

STEPS = {
    generate_embeddings: STORES,
    generate_predictions: ("probabilities", "probability_basis"),
    generate_token_grams: tuple(f"token_gram_{name}" for name in GRAM_NAMES),
    generate_token_embeddings: tuple(f"token_embedding_{name}" for name in GRAM_NAMES),
    generate_joint_embedding: ("joint_embedding",),
    generate_aion_predictions: tuple(f"aion_prediction_{mode}" for mode in MODES),
    train_text_regression: (
        "text_views",
        "text_views_held_out",
        "text_regression",
        "text_bases",
    ),
    generate_text_vectors: ("text_vectors", "text_query_mean"),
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
}


def build(repository: str | None = None, fresh: bool = False) -> None:
    """Build every data product, and optionally upload them.

    Builds the products, in order, from the ``hanbangwu/alphauniverse-cosmos``
    dataset at its pinned revision into the directory named by
    ``ALPHAUNIVERSE_DATA_DIR``, ``artifacts`` by default. A step runs when any
    of its products is missing or an earlier step ran, so a stopped build
    resumes; each product appears under its name only once written in full.
    Runs on the machine it is called on; the AION steps need a GPU.

    Parameters
    ----------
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
    if fresh:
        shutil.rmtree(config.BUILD_DIR, ignore_errors=True)
    ran = False
    for step, roles in STEPS.items():
        if ran or not all(config.stored(role) for role in roles):
            step()
            ran = True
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
