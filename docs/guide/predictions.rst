Predictions
===========

An :term:`AION prediction` is what AION expects one of a galaxy's observations to look like, given everything else it has seen of the galaxy (:doc:`concepts`). Every galaxy has one in every survey, including surveys that never observed it.

Each slot's predicted distribution over codes is turned back into an observation by the mode's :term:`codec`. An image or spectrum decodes the expected value of the codec's internal representation under the prediction at every slot; a catalog value or the redshift is the median of its predicted distribution. AION never predicts a spectrum's overall flux, so a predicted spectrum has its shape but not its brightness.

Using it
--------

.. code-block:: python

   import matplotlib.pyplot as plt

   import alphauniverse

   image = alphauniverse.predict_image("<object_id>", "hsc")        # (5, 96, 96): g, r, i, z, y
   spectrum = alphauniverse.predict_spectrum("<object_id>", "desi")  # astropy Table
   catalog = alphauniverse.predict_tabular("<object_id>", "ls")     # one row, LS_TABLE_COLUMNS

   plt.plot(spectrum["wavelength"], spectrum["flux"])

``predict_tabular`` with ``"desi"`` or ``"sdss"`` gives the predicted redshift ``Z``, the same for both: AION reads one redshift per galaxy.
