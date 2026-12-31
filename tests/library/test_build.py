from pathlib import Path

import numpy as np
import pytest

import alphauniverse
from alphauniverse import build as build_module
from alphauniverse import data
from alphauniverse.config import OBJECT_ID, WEMM_DIM
from alphauniverse.text_search import text_search
from alphauniverse.text_search.artifacts import text_projector, text_views
from tests.products import observed_source


def test_a_build_into_a_non_empty_directory_runs_only_when_fresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build refuses a directory holding files, and empties it first when fresh."""
    ran = []
    monkeypatch.setattr(build_module, "STEPS", {ran.append: ("tokens",)})
    monkeypatch.setattr(build_module, "source_dataset", lambda *_: None)
    (tmp_path / "tokens.lance").mkdir()

    with pytest.raises(FileExistsError):
        build_module.build(tmp_path, "source")
    assert not ran

    build_module.build(tmp_path, "source", fresh=True)

    assert len(ran) == 1
    assert not (tmp_path / "tokens.lance").exists()


class TextModel:
    """Embeds anything as a random unit vector."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng(0)

    def encode_document(
        self, documents: list, normalize_embeddings: bool
    ) -> np.ndarray:
        found = self.rng.standard_normal((len(documents), WEMM_DIM)).astype(np.float32)
        return found / np.linalg.norm(found, axis=1, keepdims=True)

    encode_query = encode_document


def test_a_build_of_real_galaxies_can_be_searched(
    shallow: None, root: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building every product, in order, from galaxies that surveys only partly cover gives files the public searches read back."""
    source = observed_source(
        [(), ("sdss",), ("hsc", "sdss"), ("hsc", "desi", "sdss"), ("desi",)]
    )
    model = TextModel()
    for module, name, value in (
        (build_module, "source_dataset", lambda *_: source),
        (text_views, "text_model", lambda: model),
        (text_search, "text_model", lambda: model),
        (text_views, "TEXT_VIEW_COUNT", 40),
        (text_projector, "TEXT_VIEW_COUNT", 40),
        (text_views, "VIEWS_PER_PART", 20),
        (text_views, "HELD_OUT_GALAXIES", 2),
        (text_views, "PLOTTERS", 2),
        (text_projector, "TRAINING_STEPS", 2),
        (text_projector, "WANDB_MODE", "disabled"),
        (data, "hugging_face_root", lambda: root),
    ):
        monkeypatch.setattr(module, name, value)

    build_module.build(Path(root), "source")

    names = source[OBJECT_ID]
    spectrum = np.zeros(alphauniverse.SPECTRUM_TOKENS, bool)
    spectrum[100:110] = True
    data.data.cache_clear()
    try:
        slot = alphauniverse.search_by_slot(
            names[2], hsc_image=np.eye(24), desi_spectrum=spectrum, sdss_table=[True]
        )
        mode = alphauniverse.search_by_mode(names[2], ["hsc_image", "desi_spectrum"])
        observed = alphauniverse.search_by_mode(
            names[0], ["hsc_table", "desi_spectrum"], observed_only=True
        )
        text = alphauniverse.search_by_text("a red galaxy")
    finally:
        data.data.cache_clear()

    lacking = {
        names[0]: [],
        names[1]: [],
        names[2]: ["hsc_image"],
        names[3]: ["hsc_image", "desi_spectrum"],
        names[4]: ["desi_spectrum"],
    }
    for found in (slot, mode):
        assert found.galaxies[0] == names[2]
        assert sorted(found.galaxies) == sorted(names)
        # The query's own vectors are in the index, so it matches itself fully.
        np.testing.assert_allclose(found.scores[0], 1, atol=5e-3)
        assert (found.scores[1:] < 1.001).all()
    assert mode.predicted == [lacking[name] for name in mode.galaxies]
    assert slot.predicted == [
        lacking[name] + ["sdss_table"] * (name == names[3]) for name in slot.galaxies
    ]
    assert sorted(observed.galaxies) == sorted(names[:2])
    assert set(text.galaxies) <= set(names)
    assert (np.diff(text.scores) <= 0).all()


def test_a_build_is_uploaded_only_when_asked_and_once_every_step_has_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output directory goes to the repository named, after the last step, and nowhere without one."""
    done = []

    class Api:
        def create_repo(self, repository: str, **_) -> None:
            done.append(("create", repository))

        def upload_folder(self, *, repo_id: str, folder_path: Path, **_) -> None:
            done.append(("upload", repo_id, folder_path))

    monkeypatch.setattr(build_module, "HfApi", Api)
    monkeypatch.setattr(build_module, "source_dataset", lambda *_: None)
    monkeypatch.setattr(
        build_module,
        "STEPS",
        {lambda _: done.append("first"): (), lambda _: done.append("last"): ()},
    )

    build_module.build(tmp_path, "source")
    assert done == ["first", "last"]

    build_module.build(tmp_path, "source", upload_to="someone/built")
    assert done[2:] == [
        "first",
        "last",
        ("create", "someone/built"),
        ("upload", "someone/built", tmp_path),
    ]
