import argparse
import shutil
from pathlib import Path

import modal
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from modal.volume import FileEntryType
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from alphauniverse.config import (
    ARTIFACTS,
    BUILD_DIR,
    OBJECT_ID,
    SEED,
    artifact,
    save_table,
)
from alphauniverse.dataset.dataset import dataset
from modal_app import CACHE_PATH, build_image, cache_volume
from server.config import SERVER_ARTIFACTS, server_artifact

FOLDER = ".dev_subset"
GALAXIES = 128
COPIED = {
    "probability_basis",
    "text_bases",
    "text_query_mean",
    "parametric_umap",
    "text_regression",
}
SHARED_PARTS = {"singular_values"}

app = modal.App("alphauniverse-dev-subset")
image = build_image.add_local_python_source("modal_app")


def table(source: Path, kind: str, kept_ids: pa.Array, target: Path) -> None:
    kept = ds.dataset(source, format=kind).to_table(
        filter=pc.field("object_id").isin(kept_ids)
    )
    if source.is_dir():
        target.mkdir()
        target = target / f"part-00000.{kind}"
    if kind == "arrow":
        save_table(target, kept)
    else:
        pq.write_table(kept, target)


def gram(source: Path, rows: np.ndarray) -> np.ndarray:
    with safe_open(source, framework="np") as found:
        stored = found.get_slice("gram")
        return np.stack([stored[row : row + 1][0, rows] for row in rows.tolist()])


@app.function(image=image, timeout=60 * 60, volumes={CACHE_PATH: cache_volume})
def cut(galaxies: int) -> None:
    target = Path(CACHE_PATH, FOLDER)
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir()
    everyone = dataset()
    rows = np.sort(
        np.random.default_rng(SEED).choice(everyone.num_rows, galaxies, replace=False)
    )
    everyone.select(rows).save_to_disk(target / "dataset")
    kept_ids = everyone.data.column(OBJECT_ID).combine_chunks().take(rows)
    sources = {role: artifact(role) for role in ARTIFACTS} | {
        role: server_artifact(role) for role in SERVER_ARTIFACTS
    }
    for role, source in sources.items():
        kind, written = source.suffix[1:], target / source.name
        if role in COPIED:
            shutil.copy(source, written)
        elif kind in ("arrow", "parquet"):
            table(source, kind, kept_ids, written)
        elif role.startswith("token_gram_"):
            save_file({"gram": gram(source, rows)}, written)
        else:
            save_file(
                {
                    part: values if part in SHARED_PARTS else values[rows]
                    for part, values in load_file(source).items()
                },
                written,
            )
    cache_volume.commit()


def download() -> None:
    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    for entry in cache_volume.listdir(FOLDER, recursive=True):
        if entry.type == FileEntryType.FILE:
            path = BUILD_DIR / Path(entry.path).relative_to(FOLDER)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as file:
                cache_volume.read_file_into_fileobj(entry.path, file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--galaxies", type=int, default=GALAXIES)
    galaxies = parser.parse_args().galaxies
    with modal.enable_output(), app.run():
        cut.remote(galaxies)
    download()
    total = sum(path.stat().st_size for path in BUILD_DIR.rglob("*") if path.is_file())
    print(f"{galaxies} galaxies -> {BUILD_DIR} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
