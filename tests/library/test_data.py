import pytest

from alphauniverse import data


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({}, "hf://datasets/hanbangwu/alphauniverse"),
        ({"ALPHAUNIVERSE_DATA": "someone/else"}, "hf://datasets/someone/else"),
        (
            {"ALPHAUNIVERSE_DATA_REVISION": "v1"},
            "hf://datasets/hanbangwu/alphauniverse@v1",
        ),
    ],
)
def test_the_environment_names_the_repository_and_revision_read(
    environment: dict[str, str], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The data comes from the repository and the revision the environment names, else from the latest of the published one."""
    for name in ("ALPHAUNIVERSE_DATA", "ALPHAUNIVERSE_DATA_REVISION"):
        monkeypatch.delenv(name, raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert data.hugging_face_root() == expected
