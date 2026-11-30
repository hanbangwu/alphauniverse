from functools import cache

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyarrow.fs import LocalFileSystem

from alphauniverse.config import (
    ARTIFACTS,
    artifact,
)


@cache
def source(role: str) -> ds.Dataset:
    return ds.dataset(
        artifact(role),
        format=ARTIFACTS[role],
        filesystem=LocalFileSystem(use_mmap=True),
    )


@cache
def tokens() -> pa.Table:
    return source("tokens").to_table()


@cache
def object_ids() -> pa.Array:
    return tokens().column("object_id").combine_chunks()


def rows(identifiers: pa.Array | list[str]) -> np.ndarray:
    found = pc.index_in(identifiers, value_set=object_ids())
    if found.null_count:
        raise ValueError("unknown object_id")
    return found.to_numpy()


@cache
def observed(column: str) -> np.ndarray:
    return pc.is_valid(tokens().column(column)).to_numpy()
