from pathlib import Path

import pyarrow as pa
import pytest

from alphauniverse import build as build_module
from alphauniverse import config
from alphauniverse.config import ARTIFACTS, save_table


def test_every_artifact_is_written_by_exactly_one_step() -> None:
    """Every artifact has exactly one build step, so none is never written or written twice."""
    written = [role for roles in build_module.STEPS.values() for role in roles]

    assert sorted(written) == sorted(ARTIFACTS)


def test_a_build_resumes_at_the_first_step_missing_a_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stopped build reruns from the first step with a missing product, and every step after it."""
    ran = []
    steps = {
        (lambda name=name: ran.append(name)): (name,)
        for name in ("tokens", "probabilities", "joint_embedding")
    }
    monkeypatch.setattr(config, "BUILD_DIR", tmp_path)
    monkeypatch.setattr(build_module, "STEPS", steps)
    for role in ("tokens", "joint_embedding"):
        save_table(role, pa.table({}))

    build_module.build()

    assert ran == ["probabilities", "joint_embedding"]
