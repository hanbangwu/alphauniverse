import numpy as np
import pytest
from aion.fourm.modality_info import MODALITY_INFO
from datasets import Dataset

from alphauniverse.config import LS_TABLE_COLUMNS
from alphauniverse.predictions.build import observations
from tests.products import GALAXIES, Fakes, write_tokens

SIZE = MODALITY_INFO["tok_image"]["input_size"] + 8


def test_table_errors_do_not_depend_on_which_galaxies_are_read(
    products: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catalog errors come from all observed galaxies, not from the batch being read."""
    write_tokens()
    columns = LS_TABLE_COLUMNS
    rng = np.random.default_rng(2)
    rows = Dataset.from_dict(
        {column: rng.lognormal(size=GALAXIES).tolist() for column in columns}
    )
    monkeypatch.setattr(observations, "dataset", lambda: rows)
    galaxies = observations.observed("ls_table")

    values, errors = observations.table_values("ls_table", galaxies)
    _, batch_errors = observations.table_values("ls_table", galaxies[2:5])

    np.testing.assert_array_equal(batch_errors, errors[2:5])
    assert values.shape == errors.shape == (len(galaxies), len(columns))


def test_values_are_taken_in_the_order_the_galaxies_are_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catalog values come back in the order the galaxies are asked for."""
    rows = Dataset.from_dict({"value": [0.0, 1.0, 2.0, 3.0, 4.0]})
    monkeypatch.setattr(observations, "dataset", lambda: rows)

    found = observations.column_values("value", np.array([3, 1, 4]))

    np.testing.assert_array_equal(found, [3.0, 1.0, 4.0])
