import modal

CACHE_PATH = "/cache"

app = modal.App("alphauniverse")

cache_volume = modal.Volume.from_name("alphauniverse-cache", create_if_missing=True)

environment = {
    "ALPHAUNIVERSE_DATA_DIR": CACHE_PATH,
    "HF_HOME": CACHE_PATH,
    "WANDB_DIR": CACHE_PATH,
}


build_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(groups=["build"], extra_options="--no-dev")
    .env(environment)
    .add_local_python_source("alphauniverse")
)


@app.function(
    image=build_image,
    gpu="L4",
    cpu=(4, 8),
    memory=(16 * 1024, 128 * 1024),
    timeout=24 * 60 * 60,
    volumes={CACHE_PATH: cache_volume},
    env={"ALPHAUNIVERSE_DATA_DIR": f"{CACHE_PATH}/artifacts"},
    secrets=[
        modal.Secret.from_name("wandb-secret"),
        modal.Secret.from_name("huggingface-secret"),
    ],
)
def generate_artifacts(repository: str | None = None, fresh: bool = False) -> None:
    from alphauniverse.build import build

    build(repository, fresh)
    cache_volume.commit()
