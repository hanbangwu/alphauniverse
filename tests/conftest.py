import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from alphauniverse.build import Build
from tests.products import fakes, using


@pytest.fixture
def products() -> Iterator[Build]:
    with using(fakes()) as found:
        yield found


@pytest.fixture(scope="module")
def random_weights() -> Iterator[None]:
    import torch
    from aion.codecs import config as codec_config
    from huggingface_hub import hf_hub_download

    from alphauniverse.config import device
    from alphauniverse.encoding.artifacts import encode as encode_module

    def read_config(repository: str, filename: str) -> dict:
        return json.loads(Path(hf_hub_download(repository, filename)).read_text())

    def load(codec_class: type, repository: str, modality: type) -> object:
        torch.manual_seed(0)
        config = read_config(repository, f"codecs/{modality.name}/config.json")
        return codec_class(**config).eval()

    torch.manual_seed(0)
    config = read_config(codec_config.HF_REPO_ID, "config.json")
    network = encode_module.AION(config | {"encoder_depth": 1, "decoder_depth": 1})
    network = network.to(device()).eval()
    network.requires_grad_(False)
    encode_module.CodecManager._load_codec_from_hf.cache_clear()
    with pytest.MonkeyPatch.context() as patch:
        for codec_class in set(codec_config.MODALITY_CODEC_MAPPING.values()):
            patch.setattr(codec_class, "from_pretrained", classmethod(load))
        patch.setattr(encode_module, "model", lambda: network)
        yield
    encode_module.CodecManager._load_codec_from_hf.cache_clear()
