import numpy as np
import pytest
from astropy.stats import mad_std
from datasets import Dataset

from alphauniverse.build import Build
from alphauniverse.config import HSC_TABLE_COLUMNS, REDSHIFT, REDSHIFT_COLUMNS
from alphauniverse.predictions.artifacts import observations
from tests.products import COVERAGE, GALAXIES, write_tokens


@pytest.fixture
def source() -> Dataset:
    """HSC values and magnitude errors, far off where the tokens have no HSC cell."""
    rng = np.random.default_rng(2)
    columns = (*HSC_TABLE_COLUMNS, *observations.MAGNITUDE_ERRORS.values())
    return Dataset.from_dict(
        {
            column: [
                value if seen else 1e6
                for value, seen in zip(
                    rng.lognormal(size=GALAXIES).tolist(), COVERAGE["hsc"], strict=True
                )
            ]
            for column in columns
        }
    )


def test_a_column_without_errors_takes_its_scatter_over_every_observed_galaxy(
    products: Build, source: Dataset
) -> None:
    """A catalog value's error is its column's robust scatter over all the galaxies its survey observed, whichever are read, unless it is a magnitude."""
    write_tokens(products.tokens)
    galaxies = np.array([4, 0])

    values, errors = observations.table_values(
        products.tokens, source, "hsc_table", galaxies
    )

    for index, column in enumerate(HSC_TABLE_COLUMNS):
        stored = np.array(source[column])
        np.testing.assert_array_equal(values[:, index], stored[galaxies])
        expected = (
            np.array(source[observations.MAGNITUDE_ERRORS[column]])[galaxies]
            if "cmodel_mag" in column
            else mad_std(stored[COVERAGE["hsc"]])
        )
        np.testing.assert_allclose(errors[:, index], expected)


def test_a_redshift_and_its_error_come_from_the_usable_survey(products: Build) -> None:
    """Each galaxy's redshift and error are both from the survey whose redshift AION was given."""
    desi, sdss = REDSHIFT_COLUMNS.values()
    source = Dataset.from_dict(
        dict(zip(desi, ([0.1, 0.2, None], [0.01, 0.02, None], [False, True, None])))
        | dict(zip(sdss, ([0.4, 0.5, 0.6], [0.04, 0.05, 0.06], [False] * 3)))
    )

    values, errors = observations.table_values(
        products.tokens, source, REDSHIFT, np.array([2, 0, 1])
    )

    np.testing.assert_array_equal(values, [[0.6], [0.1], [0.5]])
    np.testing.assert_array_equal(errors, [[0.06], [0.01], [0.05]])
