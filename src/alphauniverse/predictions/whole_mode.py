from collections.abc import Collection
from functools import cache
from typing import Protocol

import numpy as np
import pyarrow as pa
import torch

from alphauniverse.config import MODES, save_table, stored_table, tensor, tensor_array


class TokenSearch(Protocol):
    """Each gram's token embedding cut to ``SEARCH_RANK`` components, in ``tokens`` order."""

    def parts(self, name: str) -> dict[str, np.ndarray]:
        """A gram's ``queries`` and ``galleries`` (galaxies × ``SEARCH_RANK``) and ``offsets``."""
        ...

    def save(
        self, name: str, object_ids: pa.Array, parts: dict[str, np.ndarray]
    ) -> None: ...


class TokenSearchFiles:
    def parts(self, name: str) -> dict[str, np.ndarray]:
        found = stored_table(f"token_search_{name}").to_table()
        return {part: tensor(found.column(part)) for part in PARTS}

    def save(
        self, name: str, object_ids: pa.Array, parts: dict[str, np.ndarray]
    ) -> None:
        save_table(
            f"token_search_{name}",
            pa.table(
                {"object_id": object_ids}
                | {part: tensor_array(parts[part]) for part in PARTS}
            ),
        )


PARTS = ("queries", "galleries", "offsets")
TOKEN_SEARCH_STORE: TokenSearch = TokenSearchFiles()


@cache
def stored(name: str) -> dict[str, torch.Tensor]:
    found = TOKEN_SEARCH_STORE.parts(name)
    return {part: torch.tensor(found[part]) for part in PARTS}


def scores(queries: torch.Tensor, found: dict[str, torch.Tensor]) -> torch.Tensor:
    return queries @ found["galleries"].T + found["offsets"]


def whole_mode_totals(
    galaxies: np.ndarray, modes: Collection[str], anywhere: Collection[str]
) -> dict[str, np.ndarray]:
    totals = {}
    for mode in MODES:
        if mode in modes:
            found = stored(f"{mode}_anywhere" if mode in anywhere else mode)
            matched = scores(found["queries"][galaxies], found)
            totals[mode] = matched.double().numpy()
    return totals


def contributions(totals: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        mode: (values - values.mean(axis=-1, keepdims=True))
        / values.std(axis=-1, keepdims=True)
        / len(totals)
        for mode, values in totals.items()
    }
