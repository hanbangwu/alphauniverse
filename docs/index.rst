alphaUniverse
=============

alphaUniverse is a Python library for searching the galaxies of the COSMOS field through AION :cite:p:`parker2025aion`, Polymathic AI's foundation model for astronomy: by parts of a galaxy's image, spectrum or catalog values, by whole surveys, or in plain English, and reading what AION expects each galaxy to look like. :doc:`getting-started` installs it and runs a first search; :doc:`guide/concepts` explains what AION does, assuming no machine-learning background.

The `alphaUniverse website <https://alphauniverse.aiforscientists.org>`_ is built on the library.

The data
--------

``hanbangwu/alphauniverse-cosmos`` is Legacy Survey DR10 south over a √2° × √2° box on COSMOS, crossmatched against HSC PDR3, DESI EDR SV3 and SDSS. AION reads all four:

================== ======== =====================================================
Survey             Modality What AION reads
================== ======== =====================================================
Legacy Survey DR10 image    96 × 96 px (25″) *g r i z* cutout; 12 catalog values
HSC PDR3           image    96 × 96 px (16″) *g r i z y* cutout; 13 catalog values
DESI EDR SV3       spectrum 3500–10463 Å, resampled to 0.8 Å
SDSS               spectrum 3500–10463 Å, resampled to 0.8 Å
================== ======== =====================================================

It also reads one spectroscopic redshift per galaxy: DESI's if unflagged and at most 6, else SDSS's under the same test.

.. toctree::

   getting-started

.. toctree::
   :caption: User guide

   guide/concepts
   guide/search
   guide/query-maps
   guide/text-search
   guide/predictions

.. toctree::
   :caption: Reference

   api
   glossary
   references

.. toctree::
   :caption: Development

   dev/commands
   dev/internals
