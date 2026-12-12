Text search
===========

Text search ranks galaxies by how close a sentence is to their predicted views. AION reads no text, so alphaUniverse uses a second model, :term:`WeMM-Embedding`, which places images and text in one space where a picture and a description of it lie close together (`model card <https://huggingface.co/tencent/WeMM-Embedding-9B>`_), cut to its first 1,024 dimensions. What WeMM-Embedding can read about a galaxy are its :term:`views <view>`: its color images, plots of its spectra, and each catalog value and its redshift written out as text.

.. raw:: html
   :file: ../figures/text-search.svg

Text search works per :term:`AION modality`, as whole-mode search does: each image survey, each spectrum survey, each catalog column and the redshift, 30 in all. Its input for galaxy :math:`g` in AION modality :math:`a` is the galaxy's mean vector there, :math:`m_{g,a}` of :doc:`search`: the mean over the modality's slots of AION's vectors for each code, weighted by the code's predicted probability. A network maps it to WeMM-Embedding's space. Given :math:`m_{g,a}` and one of the modality's three view kinds, the observation, the :term:`AION prediction` and a sample of AION's predictions, it predicts the average over the galaxy's views of that type of each view's WeMM-Embedding embedding less the type's mean, at unit length. It learns by least squares from views of the galaxies outside the :term:`held out` set. Being an average of unit vectors, a prediction is shorter where a galaxy's views of a type disagree. A galaxy's :term:`text vector` in the modality, :math:`v_{g,a}`, is the mean of its three kinds' predictions, so every galaxy has one in every AION modality, observed or not.

A query :math:`t` is embedded by WeMM-Embedding after the prefix *Search galaxy spectra, images and catalog measurements for:*, which tells the model what kind of data it is searching, and, less the mean embedding of 10,080 generic queries under the same prefix, scaled to unit length, :math:`\tilde t`. The generic queries are every combination of three framings or none, 13 adjectives or none, 15 kinds of galaxy and 11 endings or none, such as *an image of a dusty spiral galaxy with a dust lane*.

Text vectors of different AION modalities score on different scales: text lies closer to catalog text than to pictures. So each modality's vectors are centered on their mean over galaxies, :math:`\langle v_a \rangle`, and divided by :math:`\sigma_a`, the standard deviation of their scores against the generic queries over every galaxy and query. A galaxy scores its best AION modality:

.. math::

   s(g \mid t) = \max_a \frac{(v_{g,a} - \langle v_a \rangle) \cdot \tilde t}{\sigma_a}.

Every galaxy's 30 calibrated vectors form one :term:`inverted file index`, with :math:`\lfloor 4\sqrt{N} \rfloor` clusters for :math:`N` vectors, searched as in :doc:`search` with 16 clusters per query. A galaxy none of whose vectors are in them is not ranked. Each mode's score is the same maximum over its AION modalities in the clusters searched.

Using it
--------

.. code-block:: python

   import alphauniverse

   found = alphauniverse.search_by_text("a merging pair of galaxies with tidal tails", matches=10)

``found.galaxies`` lists the matches, best first, ``found.scores`` their scores :math:`s(g \mid t)`, and ``found.modality_scores`` each mode's score, which shows whether a galaxy matched through its image, its spectrum or its catalog values. The first search loads WeMM-Embedding, which is best run on a GPU.
