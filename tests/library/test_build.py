from pathlib import Path

import pytest

from alphauniverse import build as build_module
from alphauniverse import config
from alphauniverse.config import ARTIFACTS, artifact


def test_every_artifact_is_written_by_exactly_one_step() -> None:
    written = [role for roles in build_module.STEPS.values() for role in roles]

    assert sorted(written) == sorted(ARTIFACTS)


def test_a_build_resumes_at_the_first_step_missing_a_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran = []
    steps = {
        (lambda name=name: ran.append(name)): (name,)
        for name in ("tokens", "probabilities", "joint_embedding")
    }
    monkeypatch.setattr(config, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(build_module, "STEPS", steps)
    for roles in steps.values():
        artifact(roles[0]).touch()
    artifact("probabilities").unlink()

    build_module.build(tmp_path)

    assert ran == ["probabilities", "joint_embedding"]
