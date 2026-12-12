Getting started
===============

Install
-------

alphaUniverse needs Python 3.12 or later. Install it from GitHub:

.. code-block:: sh

   pip install git+https://github.com/hanbangwu/alphauniverse

Data
----

The library reads its data over HTTP from a Hugging Face dataset repository, named by the ``ALPHAUNIVERSE_DATA`` environment variable. Ours is ``hanbangwu/alphauniverse``:

.. code-block:: sh

   export ALPHAUNIVERSE_DATA=hanbangwu/alphauniverse

``ALPHAUNIVERSE_DATA_REVISION`` pins a revision of it; the latest is read when it is unset. Each search reads only the parts of the data it needs. Galaxies are named by their Legacy Survey ``object_id``.

A first search
--------------

Find galaxies from a description, then read what AION predicts for the best match:

.. code-block:: python

   import alphauniverse

   found = alphauniverse.search_by_text("a spiral galaxy with a bright bar", matches=10)
   best = found.galaxies[0]

   alphauniverse.predict_tabular(best, "desi")  # predicted redshift
   alphauniverse.search_by_mode(best, ["ls_image"], matches=10).galaxies

Text search loads a 9-billion-parameter model on first use and is best run on a GPU; every other function runs on a CPU. The :doc:`guide/concepts` page explains what AION does, and each page of the user guide explains one feature and shows how to use it.
