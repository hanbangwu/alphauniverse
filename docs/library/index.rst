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

The library reads its data products over HTTP from the Hugging Face dataset repository ``ALPHAUNIVERSE_DATA``, which must be set (``hanbangwu/alphauniverse`` holds ours), at revision ``ALPHAUNIVERSE_DATA_REVISION``, its latest when unset. Tables are read a part at a time, such as only the clusters a search probes; arrays are read whole. :func:`alphauniverse.build.build`, which needs a GPU, builds and uploads them.

Galaxies are named by their Legacy Survey ``object_id``.

Example
-------

Find the 10 galaxies with a Legacy Survey cell AION predicts most like one of a galaxy's central cells:

.. code-block:: python

   import numpy as np

   import alphauniverse

   core = np.zeros(alphauniverse.IMAGE_TOKEN_GRID, bool)
   core[10:14, 10:14] = True
   found = alphauniverse.search_by_slot("<object_id>", ls_image=core, matches=10)
   found.galaxies, found.scores

.. toctree::
   :hidden:

   reference
