Glossary
========

.. glossary::
   :sorted:

   AION modality
      One kind of :term:`token` with its own vocabulary of :term:`codes <code>`: each image survey, each spectrum survey, each catalog column and the redshift, 30 in all. See :doc:`methods/search`.

   code
      One entry in a :term:`codec`'s fixed vocabulary. A :term:`token` is the code of one piece of an observation.

   codec
      A small network that turns one kind of observation (an image, a spectrum, a catalog value) into :term:`tokens <token>` and back. See :doc:`concepts`.

   cosine similarity
      The cosine of the angle between two vectors: 1 when they point the same way, 0 when they are perpendicular, −1 when they point opposite ways. It ignores their lengths.

   embedding
      The vector of 768 numbers AION's encoder returns for a :term:`token`. It depends on all of the galaxy's tokens.

   foundation model
      A large network trained once on broad data and then used unchanged for many tasks.

   held out
      Left out of a network's training and used only to test it.

   identification
      How surely a :term:`held out` galaxy's :term:`view` picks out its galaxy: the fraction of the other held-out galaxies whose predictions for the view's type score below its own galaxy's, averaged over each view type's views and then over the types. Chance is 0.5. See :doc:`dev/reference`.

   inverted file index
      A set of vectors split into clusters, each listed under its centroid, so a search compares a query with the centroids and reads only the clusters of the most similar ones. See :doc:`methods/search`.

   mean embedding
      The average of a galaxy's encoded :term:`embeddings <embedding>`, one vector per galaxy.

   mode
      One kind of observation from one survey: the Legacy Survey or HSC image, the DESI or SDSS spectrum, the Legacy Survey or HSC catalog values, or the redshift.

   partial correlation
      The correlation between two quantities after removing, from each, the part a third quantity explains linearly. See :doc:`methods/query-maps`.

   prediction
      The probability AION assigns to each :term:`code` at a :term:`slot`, given the galaxy's tokens. See :doc:`concepts`.

   slot-level search
      Search from selected :term:`slots <slot>` of a galaxy, ranked by the best :term:`cosine similarity` of a galaxy's :term:`slot vectors <slot vector>` to any selected slot's. See :doc:`methods/search`.

   slot vector
      A :term:`slot`'s :term:`prediction` as one unit vector: AION's vectors for each :term:`code` of the slot's kind of token, weighted by the code's probability. See :doc:`methods/search`.

   slot
      A position a :term:`token` can occupy: one image cell, one spectral window, one catalog value or the redshift. A galaxy has 1,722.

   AION prediction
      A galaxy's :term:`prediction` in one :term:`mode` turned back into an observation by the mode's :term:`codec`: an image, a spectrum's shape, or a catalog value or redshift. See :doc:`dev/reference`.

   text vector
      A galaxy's predicted place in :term:`WeMM-Embedding`'s space for one :term:`AION modality`: the average, over its observation, :term:`AION prediction` and a sample, of where its :term:`views <view>` of that modality are predicted to lie. See :doc:`methods/text-search`.

   token
      The integer a :term:`codec` assigns to one piece of an observation, such as a 4 × 4 px image cell or a 25.6 Å spectral window.

   transformer
      A network that reads a sequence of tokens and lets the output for each depend on every other token in the sequence.

   view
      One input to :term:`WeMM-Embedding` describing a galaxy: an image, a spectrum plot, or one catalog value or the redshift as text, made from its observation, its :term:`AION prediction` or a sample of AION's predictions. See :doc:`dev/reference`.

   WeMM-Embedding
      Tencent's model that places images, plots and text in one space, so that a picture and a description of it lie close together; text search uses its 9-billion-parameter version, cut to 1,024 dimensions. See :doc:`methods/text-search`.

   whole-mode search
      Search over every slot of each chosen :term:`mode` at once, ranked by the mean of each galaxy's :term:`slot vectors <slot vector>` before normalizing. See :doc:`methods/search`.
