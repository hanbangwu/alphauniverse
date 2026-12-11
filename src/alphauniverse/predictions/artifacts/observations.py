import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from astropy.stats import mad_std
from datasets import Dataset

from alphauniverse.config import (
    DATASET_HSC_SUFFIX,
    HSC_TABLE_COLUMNS,
    LS_TABLE_COLUMNS,
    MODE_SURVEYS,
    REDSHIFT,
    REDSHIFT_COLUMNS,
)
from alphauniverse.encoding.store import Cells
from alphauniverse.encoding.store import observed as observed_in
from alphauniverse.source import redshift

MAGNITUDE_ERRORS = {
    f"{band}_cmodel_mag{DATASET_HSC_SUFFIX}": f"{band}_cmodel_magerr{DATASET_HSC_SUFFIX}"
    for band in "grizy"
}


def observed(tokens: Cells, mode: str) -> np.ndarray:
    return np.flatnonzero(observed_in(tokens, MODE_SURVEYS[mode]))


def covering(column: pa.ChunkedArray, galaxies: np.ndarray) -> pa.Array:
    first = int(galaxies.min())
    return column.slice(first, int(galaxies.max()) + 1 - first).combine_chunks()


def taken(column: pa.ChunkedArray, galaxies: np.ndarray) -> pa.Array:
    return covering(column, galaxies).take(pa.array(galaxies - galaxies.min()))


def column_values(data: Dataset, column: str, galaxies: np.ndarray) -> np.ndarray:
    values = pc.fill_null(taken(data.data.column(column), galaxies), np.nan)
    return values.to_numpy().astype(np.float64)


def redshift_rows(data: Dataset, galaxies: np.ndarray) -> list[dict]:
    columns = [column for survey in REDSHIFT_COLUMNS.values() for column in survey]
    return pa.table(
        {column: taken(data.data.column(column), galaxies) for column in columns}
    ).to_pylist()


def table_values(
    tokens: Cells, data: Dataset, mode: str, galaxies: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if mode == REDSHIFT:
        rows = redshift_rows(data, galaxies)
        chosen = [REDSHIFT_COLUMNS[redshift(row)] for row in rows]
        return (
            np.array([[row[value]] for row, (value, _, _) in zip(rows, chosen)], float),
            np.array([[row[error]] for row, (_, error, _) in zip(rows, chosen)], float),
        )
    columns = HSC_TABLE_COLUMNS if mode == "hsc_table" else LS_TABLE_COLUMNS
    values = np.stack(
        [column_values(data, column, galaxies) for column in columns], axis=1
    )
    errors = [
        column_values(data, MAGNITUDE_ERRORS[column], galaxies)
        if column in MAGNITUDE_ERRORS
        else np.full(
            len(galaxies),
            mad_std(
                column_values(data, column, observed(tokens, mode)), ignore_nan=True
            ),
        )
        for column in columns
    ]
    return values, np.stack(errors, axis=1)
