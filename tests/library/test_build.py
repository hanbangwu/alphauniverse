from pathlib import Path

import pytest

from alphauniverse import build as build_module
from alphauniverse.config import ARTIFACTS


def test_every_artifact_is_written_by_exactly_one_step() -> None:
    """Every artifact has exactly one build step, so none is never written or written twice."""
    written = [role for roles in build_module.STEPS.values() for role in roles]

    assert sorted(written) == sorted(ARTIFACTS)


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
