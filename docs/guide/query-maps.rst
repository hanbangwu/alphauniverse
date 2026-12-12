Query maps
==========

Before or after a search, the query galaxy's image, spectrum and catalog values are shaded to show what a selection picks out.

Across the field, the shading asks, where does agreeing with :math:`q` go with matching the selection? For every other galaxy :math:`g` it takes

- :math:`T(g) = \sum_{s \in S} \log O_s(q, g)`, its score on the selection :math:`S` over every mode, unstandardized;
- :math:`A_c(g) = \log O_c(q, g)`, its agreement with :math:`q` at slot :math:`c`;
- :math:`C(g)`, its mean agreement with :math:`q` outside the selection.

A galaxy that resembles :math:`q` everywhere would make :math:`A_c` and :math:`T` correlate at every slot. The :term:`partial correlation` removes the part :math:`C` explains:

.. math::

   \rho_c = \frac{r(A_c, T) - r(A_c, C)\, r(T, C)}
   {\sqrt{\bigl(1 - r(A_c, C)^2\bigr)\bigl(1 - r(T, C)^2\bigr)}},

with :math:`r` the Pearson correlation over galaxies. A high :math:`\rho_c` marks a slot whose agreement predicts a good match beyond overall resemblance: select one emission line and the galaxy's other lines and its redshift light up. Slots next to the selection light up too, because neighboring predictions are alike.

.. raw:: html
   :file: ../figures/query-maps.svg

With **Any position**, :math:`A_c`, :math:`T` and :math:`C` use the best overlap anywhere in the other galaxy's image or spectrum, over a fixed random sample of 512 galaxies.

Using it
--------

:func:`alphauniverse.saliency` takes a selection as :func:`alphauniverse.search_by_slot` does and returns :math:`\rho_c` at every slot of every mode, shaped like that mode's mask:

.. code-block:: python

   import matplotlib.pyplot as plt
   import numpy as np

   import alphauniverse

   center = np.zeros(alphauniverse.IMAGE_TOKEN_GRID, bool)
   center[10:14, 10:14] = True
   maps = alphauniverse.saliency("<object_id>", ls_image=center)
   plt.imshow(maps["ls_image"], cmap="RdBu_r", vmin=-1, vmax=1)

``anywhere=["ls_image"]`` gives the map with **Any position**.
