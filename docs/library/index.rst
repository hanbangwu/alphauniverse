Using the library
=================

``alphauniverse`` is a Python library for searching galaxies through AION's predictions and reading those predictions. The website is built on it.

Install
-------

.. code-block:: sh

   pip install "alphauniverse[text]"

The ``text`` extra adds text search; ``build`` adds what building the data needs.

Data
----

The library reads its data products from the directory named by ``ALPHAUNIVERSE_DATA_DIR``, ``artifacts`` by default. Download the published ones from the ``hanbangwu/alphauniverse`` dataset repository, or build them with :func:`alphauniverse.build.build`, which needs a GPU.

:func:`alphauniverse.search_by_patch` instead reads its index from that repository over HTTP, at the revision the library pins: the master menu once, then only the clusters each search needs.

Galaxies are named by their Legacy Survey ``object_id``.

Example
-------

Find the 10 galaxies with a Legacy Survey cell AION predicts most like one of a galaxy's central cells:

.. code-block:: python

   import numpy as np

   import alphauniverse

   core = np.zeros(alphauniverse.IMAGE_TOKEN_GRID, bool)
   core[10:14, 10:14] = True
   found = alphauniverse.search_by_patch("<object_id>", ls_image=core, matches=10)
   found.galaxies, found.scores

.. toctree::
   :hidden:

   reference
