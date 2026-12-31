import zlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from alphauniverse.build import Build
from alphauniverse.config import WEMM_DIM, device
from alphauniverse.encoding.artifacts import encode as encode_module
from alphauniverse.text_search.artifacts import text_views
from tests.products import catalog_source, fakes, using, write_tokens


@pytest.fixture
def root(tmp_path: Path) -> str:
    return str(tmp_path / "build")


@pytest.fixture
def products() -> Iterator[Build]:
    with using(fakes()) as found:
        yield found


def view_embedding(kind: str, modality: str, galaxy: int) -> np.ndarray:
    """The unit embedding ``Encoder`` gives every view of one type of a galaxy."""
    seed = zlib.crc32(f"{kind} {modality} {galaxy}".encode())
    found = np.random.default_rng(seed).standard_normal(WEMM_DIM)
    return (found / np.linalg.norm(found)).astype(np.float32)


class Encoder:
    def encode_document(
        self, documents: list[tuple[str, str, int]], normalize_embeddings: bool
    ) -> np.ndarray:
        return np.stack([view_embedding(*document) for document in documents])


@pytest.fixture
def viewed(products: Build, monkeypatch: pytest.MonkeyPatch) -> Build:
    """A build whose text views are their own type and galaxy, embedded by
    ``view_embedding``, with two held-out galaxies."""
    write_tokens(products.tokens)

    def documents(build, view_type, galaxies, rng, pool):
        return [(*view_type, galaxy) for galaxy in galaxies.tolist()]

    monkeypatch.setattr(text_views, "documents", documents)
    monkeypatch.setattr(text_views, "text_model", Encoder)
    monkeypatch.setattr(text_views, "VIEWS_PER_PART", 6)
    monkeypatch.setattr(text_views, "HELD_OUT_GALAXIES", 2)
    return replace(products, source=catalog_source())


@pytest.fixture(scope="module")
def shallow() -> Iterator[None]:
    """AION with its trained weights, cut to its first encoder and decoder blocks."""
    network = encode_module.AION.from_pretrained("polymathic-ai/aion-base")
    network.encoder = network.encoder[:1]
    network.decoder = network.decoder[:1]
    network = network.to(device()).eval()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(encode_module, "model", lambda: network)
        yield
