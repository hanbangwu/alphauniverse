from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, get_args

import astropy.units as u
import numpy as np
from astropy.table import Table
from numpy.typing import ArrayLike

from alphauniverse import config
from alphauniverse.config import AION_SPECTRUM_GRID, REDSHIFT
from alphauniverse.data import data
from alphauniverse.encoding.store import object_ids, rows
from alphauniverse.search import pql, slot_level_search, whole_mode_search
from alphauniverse.text_search.text_search import (
    TextQuery,
    embed_query,
    text_search,
)

GalaxyId = str

ImageSurvey = Literal["ls", "hsc"]
SpectrumSurvey = Literal["desi", "sdss"]
TableSurvey = Literal["ls", "hsc", "desi", "sdss"]

TokenMode = Literal["ls_image", "hsc_image", "desi_spectrum", "sdss_spectrum"]

Mode = Literal[
    "ls_image",
    "hsc_image",
    "desi_spectrum",
    "sdss_spectrum",
    "ls_table",
    "hsc_table",
    "desi_table",
    "sdss_table",
]

IMAGE_TOKEN_GRID: tuple[int, int] = (24, 24)

SPECTRUM_TOKENS: int = 272
SPECTRUM_START: u.Quantity = 3500 * u.AA
SPECTRUM_TOKEN_WIDTH: u.Quantity = 25.6 * u.AA

LS_TABLE_COLUMNS: tuple[str, ...] = (
    "EBV",
    "FLUX_G",
    "FLUX_R",
    "FLUX_I",
    "FLUX_Z",
    "FLUX_W1",
    "FLUX_W2",
    "FLUX_W3",
    "FLUX_W4",
    "SHAPE_R",
    "SHAPE_E1",
    "SHAPE_E2",
)
HSC_TABLE_COLUMNS: tuple[str, ...] = (
    "a_g",
    "a_r",
    "a_i",
    "a_z",
    "a_y",
    "g_cmodel_mag",
    "r_cmodel_mag",
    "i_cmodel_mag",
    "z_cmodel_mag",
    "y_cmodel_mag",
    "i_sdssshape_shape11",
    "i_sdssshape_shape22",
    "i_sdssshape_shape12",
)

INTERNAL_MODES: dict[str, str] = {
    "ls_image": "ls_image",
    "hsc_image": "hsc_image",
    "desi_spectrum": "desi_spectrum",
    "sdss_spectrum": "sdss_spectrum",
    "ls_table": "ls_table",
    "hsc_table": "hsc_table",
    "desi_table": REDSHIFT,
    "sdss_table": REDSHIFT,
}
TOKEN_MODES = get_args(TokenMode)
TABLE_VALUES = {slot: index for index, slot in enumerate(pql.TABLE_SLOTS)}
TABLE_SPANS = {
    "desi_table": slice(0, 1),
    "sdss_table": slice(0, 1),
    "ls_table": slice(1, 1 + len(LS_TABLE_COLUMNS)),
    "hsc_table": slice(1 + len(LS_TABLE_COLUMNS), None),
}


@dataclass(frozen=True)
class SearchBySlotResults:
    """Galaxies matching selected tokens of a query galaxy.

    Every field has one entry per galaxy: the query galaxy first, then the
    matches, best first.

    Attributes
    ----------
    galaxies : list of str
        Legacy Survey ``object_id`` of each galaxy.
    scores : numpy.ndarray
        Score the galaxies are ranked by: the best of ``modality_scores``.
    modality_scores : dict of str to numpy.ndarray
        Each selected modality's score: the highest cosine similarity between
        a selected token's vector and any of the galaxy's tokens' vectors in
        the clusters searched, or ``-inf`` if none of its tokens are in them.
    maps : dict of str to numpy.ndarray
        Each galaxy's agreement with the query galaxy at every token of every
        modality, relative to the query's most probable code: shape
        (galaxies, 24, 24) for images, (galaxies, 272) for spectra and
        (galaxies, columns) for scalars.
    predicted : list of list of str
        Selected modalities each galaxy lacks, matched on AION's prediction.
    positions : dict of str to numpy.ndarray
        For each selected image and spectrum modality, shape (galaxies,
        selected tokens): the token position of each galaxy that best matched
        each selected token.
    """

    galaxies: list[GalaxyId]
    scores: np.ndarray
    modality_scores: dict[Mode, np.ndarray]
    maps: dict[Mode, np.ndarray]
    predicted: list[list[Mode]]
    positions: dict[TokenMode, np.ndarray]


@dataclass(frozen=True)
class SearchByModeResults:
    """Galaxies matching whole modalities of a query galaxy.

    Every field has one entry per galaxy: the query galaxy first, then the
    matches, best first.

    Attributes
    ----------
    galaxies : list of str
        Legacy Survey ``object_id`` of each galaxy.
    scores : numpy.ndarray
        Score the galaxies are ranked by: the highest cosine similarity, over
        the chosen modalities, between the two galaxies' mean token vectors.
    maps : dict of str to numpy.ndarray
        As in :class:`SearchBySlotResults`.
    predicted : list of list of str
        Modalities each galaxy lacks, matched on AION's prediction.
    """

    galaxies: list[GalaxyId]
    scores: np.ndarray
    maps: dict[Mode, np.ndarray]
    predicted: list[list[Mode]]


@dataclass(frozen=True)
class SearchByTextResults:
    """Galaxies matching a text description, best first.

    Attributes
    ----------
    galaxies : list of str
        Legacy Survey ``object_id`` of each galaxy.
    scores : numpy.ndarray
        Score the galaxies are ranked by: the best of ``modality_scores``.
    modality_scores : dict of str to numpy.ndarray
        Each modality's score: the best agreement with the text of the
        galaxy's predicted views of any of its AION modalities in the clusters
        searched, or ``-inf`` if none of them are in them.
    """

    galaxies: list[GalaxyId]
    scores: np.ndarray
    modality_scores: dict[Mode, np.ndarray]


def row(galaxy: GalaxyId) -> int:
    return int(rows(data().tokens, [galaxy])[0])


def identified(found: np.ndarray) -> list[GalaxyId]:
    return object_ids(data().tokens).take(found).to_pylist()


def predict_image(galaxy: GalaxyId, survey: ImageSurvey) -> np.ndarray:
    """Return AION's prediction of a galaxy's image.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id``.
    survey : {"ls", "hsc"}
        Legacy Survey (bands g, r, i, z) or HSC (bands g, r, i, z, y).

    Returns
    -------
    numpy.ndarray
        Flux of shape (bands, 96, 96) in the survey's units: the codec's
        decoding of the expected latent under AION's predicted distribution at
        every token.

    Raises
    ------
    ValueError
        If the galaxy is unknown.
    """
    return data().aion_predictions.prediction(f"{survey}_image", [row(galaxy)])[0]


def predict_spectrum(galaxy: GalaxyId, survey: SpectrumSurvey) -> Table:
    """Return AION's prediction of a galaxy's spectrum.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id``.
    survey : {"desi", "sdss"}
        DESI or SDSS.

    Returns
    -------
    astropy.table.Table
        ``wavelength`` in Å on AION's grid and ``flux``: the codec's decoding of
        the expected latent at every token. AION does not predict the overall
        flux, so the flux is normalized.

    Raises
    ------
    ValueError
        If the galaxy is unknown.
    """
    return Table(
        {
            "wavelength": AION_SPECTRUM_GRID * u.AA,
            "flux": data().aion_predictions.prediction(
                f"{survey}_spectrum", [row(galaxy)]
            )[0],
        }
    )


def predict_tabular(galaxy: GalaxyId, survey: TableSurvey) -> Table:
    """Return AION's prediction of a galaxy's scalars from one survey.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id``.
    survey : {"ls", "hsc", "desi", "sdss"}
        ``"ls"`` and ``"hsc"`` give the columns of :data:`LS_TABLE_COLUMNS`
        and :data:`HSC_TABLE_COLUMNS`. ``"desi"`` and ``"sdss"`` give the
        redshift ``Z``: AION predicts one, the same for both.

    Returns
    -------
    astropy.table.Table
        One row: the median of AION's predicted distribution of each value.

    Raises
    ------
    ValueError
        If the galaxy is unknown.
    """
    names = {"ls": LS_TABLE_COLUMNS, "hsc": HSC_TABLE_COLUMNS}.get(survey, ("Z",))
    mode = f"{survey}_table" if survey in ("ls", "hsc") else REDSHIFT
    values = data().aion_predictions.prediction(mode, [row(galaxy)])[0]
    return Table(rows=[values.tolist()], names=names)


def slots(mask: ArrayLike, shape: tuple[int, ...], name: str) -> tuple[int, ...]:
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != shape:
        raise ValueError(f"{name} has shape {selected.shape}, not {shape}")
    return tuple(np.flatnonzero(selected).tolist())


def selection(
    galaxy: GalaxyId, masks: dict[str, ArrayLike | None], anywhere: Collection[str]
) -> dict:
    shapes = {
        "ls_image": IMAGE_TOKEN_GRID,
        "hsc_image": IMAGE_TOKEN_GRID,
        "desi_spectrum": (SPECTRUM_TOKENS,),
        "sdss_spectrum": (SPECTRUM_TOKENS,),
        "ls_table": (len(LS_TABLE_COLUMNS),),
        "hsc_table": (len(HSC_TABLE_COLUMNS),),
        "desi_table": (1,),
        "sdss_table": (1,),
    }
    chosen = {
        name: slots(mask, shapes[name], name)
        for name, mask in masks.items()
        if mask is not None
    }
    return {
        "galaxy": row(galaxy),
        **{name: found for name, found in chosen.items() if name in TOKEN_MODES},
        "table_values": tuple(
            sorted(
                {
                    TABLE_VALUES[(INTERNAL_MODES[name], slot)]
                    for name, found in chosen.items()
                    if name not in TOKEN_MODES
                    for slot in found
                }
            )
        ),
        "anywhere": tuple(anywhere),
    }


def selected(masks: dict[str, ArrayLike | None]) -> list[str]:
    return [
        name
        for name, mask in masks.items()
        if mask is not None and np.asarray(mask, dtype=bool).any()
    ]


def by_modality(values: dict[str, np.ndarray]) -> dict[Mode, np.ndarray]:
    found = {
        name: values[name].reshape(*values[name].shape[:-1], *IMAGE_TOKEN_GRID)
        for name in ("ls_image", "hsc_image")
    } | {name: values[name] for name in ("desi_spectrum", "sdss_spectrum")}
    return found | {
        name: values["table_values"][..., span] for name, span in TABLE_SPANS.items()
    }


def public(
    values: dict[str, np.ndarray], names: Collection[str]
) -> dict[Mode, np.ndarray]:
    return {
        name: values[INTERNAL_MODES[name]]
        for name in INTERNAL_MODES
        if name in names and INTERNAL_MODES[name] in values
    }


def lacking(predicted: list[list[str]], names: Collection[str]) -> list[list[Mode]]:
    return [
        [
            name
            for name in INTERNAL_MODES
            if name in names and pql.OBSERVED_IN[INTERNAL_MODES[name]] in missing
        ]
        for missing in predicted
    ]


def search_by_slot(
    galaxy: GalaxyId,
    *,
    ls_image: ArrayLike | None = None,
    hsc_image: ArrayLike | None = None,
    desi_spectrum: ArrayLike | None = None,
    sdss_spectrum: ArrayLike | None = None,
    ls_table: ArrayLike | None = None,
    hsc_table: ArrayLike | None = None,
    desi_table: ArrayLike | None = None,
    sdss_table: ArrayLike | None = None,
    observed_only: bool = False,
    matches: int = 32,
) -> SearchBySlotResults:
    """Find galaxies with a token whose AION prediction is like a selected token's.

    Each selection is a boolean mask over one modality's tokens. Every token
    of every galaxy is a vector in its AION modality's inverted file index,
    streamed from the ``hanbangwu/alphauniverse`` dataset: a selected token
    matches any token of the same AION modality, at any position. A galaxy
    lacking a selected modality, the query galaxy included, is matched on
    AION's prediction of it.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id`` of the query galaxy.
    ls_image, hsc_image : array_like of bool, optional
        Mask of shape :data:`IMAGE_TOKEN_GRID` over the image's token
        positions, indexed [row, column].
    desi_spectrum, sdss_spectrum : array_like of bool, optional
        Mask of shape (:data:`SPECTRUM_TOKENS`,). Token ``i`` covers observed
        wavelengths ``SPECTRUM_START + i * SPECTRUM_TOKEN_WIDTH`` onward.
    ls_table, hsc_table : array_like of bool, optional
        Mask of shape (12,) or (13,), in the order of
        :data:`LS_TABLE_COLUMNS` or :data:`HSC_TABLE_COLUMNS`.
    desi_table, sdss_table : array_like of bool, optional
        Mask of shape (1,) selecting the redshift token. Both select the same
        token: AION reads one redshift.
    observed_only : bool
        Drop galaxies lacking a selected modality.
    matches : int
        Number of matches, 1 to 128. Fewer come back when the clusters
        searched hold fewer galaxies.

    Returns
    -------
    SearchBySlotResults

    Raises
    ------
    ValueError
        If the galaxy is unknown, nothing is selected, or a mask has the wrong
        shape.
    """
    masks = {
        "ls_image": ls_image,
        "hsc_image": hsc_image,
        "desi_spectrum": desi_spectrum,
        "sdss_spectrum": sdss_spectrum,
        "ls_table": ls_table,
        "hsc_table": hsc_table,
        "desi_table": desi_table,
        "sdss_table": sdss_table,
    }
    found = slot_level_search.search(
        pql.Query(
            **selection(galaxy, masks, ()),
            observed_only=observed_only,
            matches=matches,
        )
    )
    names = selected(masks)
    return SearchBySlotResults(
        identified(found.galaxies),
        found.scores,
        public(found.sums, names),
        by_modality(found.maps),
        lacking(found.predicted, names),
        found.positions,
    )


def search_by_mode(
    galaxy: GalaxyId,
    modes: Collection[Mode],
    *,
    observed_only: bool = False,
    matches: int = 32,
) -> SearchByModeResults:
    """Find galaxies whose AION predictions are like a galaxy's over a whole modality.

    Each galaxy has one vector per AION modality: the mean of its tokens'
    vectors, as :func:`search_by_slot` builds them, unnormalized. Each
    modality has an inverted file index of these vectors, streamed like
    :func:`search_by_slot`'s; each catalog value and the redshift is its own
    AION modality. A galaxy scores its best match over the chosen modalities.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id`` of the query galaxy.
    modes : collection of str
        Modalities to compare, at least one. ``"desi_table"`` and
        ``"sdss_table"`` both name the redshift token.
    observed_only : bool
        Drop galaxies lacking any of ``modes``.
    matches : int
        Number of matches, 1 to 128. Fewer come back when the clusters
        searched hold fewer galaxies.

    Returns
    -------
    SearchByModeResults

    Raises
    ------
    ValueError
        If the galaxy is unknown or ``modes`` is empty.
    """
    found = whole_mode_search.search(
        pql.ModeQuery(
            galaxy=row(galaxy),
            modes=frozenset(INTERNAL_MODES[name] for name in modes),
            observed_only=observed_only,
            matches=matches,
        )
    )
    return SearchByModeResults(
        identified(found.galaxies),
        found.scores,
        by_modality(found.maps),
        lacking(found.predicted, modes),
    )


def search_by_text(text: str, matches: int = 32) -> SearchByTextResults:
    """Find galaxies matching a free-text description.

    Loads the WeMM-Embedding text model on first use.

    Parameters
    ----------
    text : str
        Description, 1 to 500 characters.
    matches : int
        Number of matches, 1 to 128.

    Returns
    -------
    SearchByTextResults
        ``modality_scores`` gives the redshift's score under both
        ``"desi_table"`` and ``"sdss_table"``.
    """
    found = text_search(
        TextQuery(text=text, matches=matches), embed_query, data().text_index
    )
    scores = dict(zip(config.MODES, found.modes.T, strict=True))
    return SearchByTextResults(
        identified(found.galaxies), found.scores, public(scores, INTERNAL_MODES)
    )


def saliency(
    galaxy: GalaxyId,
    *,
    ls_image: ArrayLike | None = None,
    hsc_image: ArrayLike | None = None,
    desi_spectrum: ArrayLike | None = None,
    sdss_spectrum: ArrayLike | None = None,
    ls_table: ArrayLike | None = None,
    hsc_table: ArrayLike | None = None,
    desi_table: ArrayLike | None = None,
    sdss_table: ArrayLike | None = None,
    anywhere: Collection[TokenMode] = (),
) -> dict[Mode, np.ndarray]:
    """Find which tokens of a galaxy go with matching a selection.

    For every token, the partial correlation over other galaxies between their
    agreement with the query galaxy at that token and their score on the
    selection, removing their overall agreement with the query galaxy.

    Parameters
    ----------
    galaxy : str
        Legacy Survey ``object_id`` of the query galaxy.
    ls_image, hsc_image, desi_spectrum, sdss_spectrum, ls_table, hsc_table, desi_table, sdss_table : array_like of bool, optional
        The selection, as in :func:`search_by_slot`.
    anywhere : collection of str
        Image and spectrum modes whose selection matches at any token
        position, as :func:`search_by_slot` matches, rather than at the same
        one. The correlation is then taken over a fixed sample of 512
        galaxies.

    Returns
    -------
    dict of str to numpy.ndarray
        One value per token: shape (24, 24) for images, (272,) for spectra and
        (columns,) for scalars.

    Raises
    ------
    ValueError
        As :func:`search_by_slot`.
    """
    masks = {
        "ls_image": ls_image,
        "hsc_image": hsc_image,
        "desi_spectrum": desi_spectrum,
        "sdss_spectrum": sdss_spectrum,
        "ls_table": ls_table,
        "hsc_table": hsc_table,
        "desi_table": desi_table,
        "sdss_table": sdss_table,
    }
    found = pql.saliency(pql.Selection(**selection(galaxy, masks, anywhere)))
    return by_modality(pql.by_mode(found))
