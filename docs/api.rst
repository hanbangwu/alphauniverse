API reference
=============

.. currentmodule:: alphauniverse

Everything below is importable from ``alphauniverse``.

Search
------

.. autofunction:: alphauniverse.search_by_slot

.. autofunction:: alphauniverse.search_by_mode

.. autofunction:: alphauniverse.search_by_text

.. autofunction:: alphauniverse.saliency

.. autoclass:: alphauniverse.SearchBySlotResults

.. autoclass:: alphauniverse.SearchByModeResults

.. autoclass:: alphauniverse.SearchByTextResults

Predictions
-----------

.. autofunction:: alphauniverse.predict_image

.. autofunction:: alphauniverse.predict_spectrum

.. autofunction:: alphauniverse.predict_tabular

Names
-----

.. autodata:: alphauniverse.Mode

   A galaxy's modes: each survey's image or spectrum, and each survey's catalog values. ``"desi_table"`` and ``"sdss_table"`` both name the redshift.

.. autodata:: alphauniverse.TokenMode

   The modes whose slots have positions: images and spectra.

Constants
---------

.. autodata:: alphauniverse.IMAGE_TOKEN_GRID

   The image slots over the 96 × 96 px cutout, 4 × 4 px each.

.. autodata:: alphauniverse.SPECTRUM_TOKENS

   The spectrum slots, each covering :data:`SPECTRUM_TOKEN_WIDTH` from :data:`SPECTRUM_START` onward.

.. autodata:: alphauniverse.SPECTRUM_START

.. autodata:: alphauniverse.SPECTRUM_TOKEN_WIDTH

.. autodata:: alphauniverse.LS_TABLE_COLUMNS

   The order of the Legacy Survey catalog values in masks and predictions.

.. autodata:: alphauniverse.HSC_TABLE_COLUMNS

   The order of the HSC catalog values in masks and predictions.
