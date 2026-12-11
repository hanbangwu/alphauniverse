import numpy as np
from aion.fourm.modality_info import MODALITY_INFO
from datasets import Dataset

from alphauniverse.build import Build
from alphauniverse.config import LS_TABLE_COLUMNS
from alphauniverse.predictions.artifacts import observations
from tests.products import GALAXIES, write_tokens

SIZE = MODALITY_INFO["tok_image"]["input_size"] + 8


def test_table_errors_do_not_depend_on_which_galaxies_are_read(
    products: Build,
) -> None:
    """Catalog errors come from all observed galaxies, not from the batch being read."""
    write_tokens(products.tokens)
    columns = LS_TABLE_COLUMNS
    rng = np.random.default_rng(2)
    rows = Dataset.from_dict(
        {column: rng.lognormal(size=GALAXIES).tolist() for column in columns}
    )
    galaxies = observations.observed(products.tokens, "ls_table")

    values, errors = observations.table_values(
        products.tokens, rows, "ls_table", galaxies
    )
    _, batch_errors = observations.table_values(
        products.tokens, rows, "ls_table", galaxies[2:5]
    )

    np.testing.assert_array_equal(batch_errors, errors[2:5])
    assert values.shape == errors.shape == (len(galaxies), len(columns))


def test_values_are_taken_in_the_order_the_galaxies_are_asked_for() -> None:
    """Catalog values come back in the order the galaxies are asked for."""
    rows = Dataset.from_dict({"value": [0.0, 1.0, 2.0, 3.0, 4.0]})
    found = observations.column_values(rows, "value", np.array([3, 1, 4]))

    np.testing.assert_array_equal(found, [3.0, 1.0, 4.0])
