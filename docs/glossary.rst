Glossary
========

.. glossary::
   :sorted:

   against-data score
      The log-likelihood of one galaxy's data under another galaxy's :term:`AION prediction`, with the data's own errors, less its log-likelihood under the median AION prediction. See :doc:`dev/reference`.

   predictive width
      How uncertain AION's prediction of a galaxy is in one :term:`mode`: the spread of the predicted codec latent, or of a predicted catalog value. See :doc:`dev/reference`.

   saturation
      A galaxy's highest possible :term:`against-data score` in a :term:`mode`: the score of an AION prediction equal to its data.

   AION prediction embedding
      A galaxy's query and gallery vectors for one :term:`mode`, from the singular value decomposition of the mode's :term:`AION prediction Gram`, as for a :term:`token embedding`.

   AION prediction Gram
      A :term:`mode`'s :term:`AION predictions <AION prediction>` compared with each other at the :term:`typical depth`: minus half the squared distance between every pair. See :doc:`dev/reference`.

   typical depth
      The median inverse variance of each pixel or value over the galaxies with data in a :term:`mode`.

   classical MDS
      Classical multidimensional scaling: each galaxy's coordinates :math:`E_g` along the eigenvectors of a double-centered symmetric matrix, scaled by the square roots of their eigenvalues, so that :math:`E_q \cdot E_g` reproduces the matrix when none of its eigenvalues is negative.

   code
      One entry in a :term:`codec`'s fixed vocabulary. A :term:`token` is the code of one piece of an observation.

   codec
      A small network that turns one kind of observation (an image, a spectrum, a catalog value) into :term:`tokens <token>` and back. See :doc:`concepts`.

   contribution
      A mode's Shapley value in a text search match's lead over the average galaxy: each view type's part, split equally among the modes it needs. See :doc:`methods/text-search`.

   cosine similarity
      The cosine of the angle between two vectors: 1 when they point the same way, 0 when they are perpendicular, −1 when they point opposite ways. It ignores their lengths.

   embedding
      The vector of 768 numbers AION's encoder returns for a :term:`token`. It depends on all of the galaxy's tokens.

   foundation model
      A large network trained once on broad data and then used unchanged for many tasks.

   Gram matrix
      A :term:`mode`'s search scores between every pair of galaxies: entry :math:`(q, g)` scores galaxy :math:`g` against query :math:`q` with every :term:`slot` of the mode selected. See :doc:`dev/reference`.

   held out
      Left out of a network's training and used only to test it.

   identification
      How surely a :term:`held out` galaxy's :term:`view` picks out its galaxy: the fraction of the other held-out galaxies whose predictions for the view's type score below its own galaxy's, averaged over each view type's views and then over the types. Chance is 0.5. See :doc:`dev/reference`.

   joint embedding
      One vector per galaxy from its :term:`token embeddings <token embedding>` or :term:`AION prediction embeddings <AION prediction embedding>`: each mode's first 256 gallery components, scaled to unit root-mean-square length about their mean, concatenated over the modes: 2,816 values for the 11 blocks.

   mean embedding
      The average of a galaxy's encoded :term:`embeddings <embedding>`, one vector per galaxy.

   mode
      One kind of observation from one survey: the Legacy Survey or HSC image, the DESI or SDSS spectrum, the Legacy Survey or HSC catalog values, or the redshift. Similarity search scores each mode separately.

   partial correlation
      The correlation between two quantities after removing, from each, the part a third quantity explains linearly. See :doc:`methods/query-maps`.

   prediction
      The probability AION assigns to each :term:`code` at a :term:`slot`, given the galaxy's tokens. See :doc:`concepts`.

   slot
      A position a :term:`token` can occupy: one image cell, one spectral window, one catalog value or the redshift. A galaxy has 1,722.

   AION prediction
      A galaxy's :term:`prediction` in one :term:`mode` turned back into an observation by the mode's :term:`codec`: an image, a spectrum's shape, or a catalog value or redshift. See :doc:`dev/reference`.

   token
      The integer a :term:`codec` assigns to one piece of an observation, such as a 4 × 4 px image cell or a 25.6 Å spectral window.

   token embedding
      A galaxy's query and gallery vectors for one :term:`mode`, from the singular value decomposition of the mode's :term:`Gram matrix`: :math:`q`'s query vector times :math:`g`'s gallery vector, plus an offset for :math:`g`, ranks :math:`g` for query :math:`q` as search does, up to the components left out. Unrelated to the :term:`embedding` of a token.

   transformer
      A network that reads a sequence of tokens and lets the output for each depend on every other token in the sequence.

   view
      One input to :term:`WeMM-Embedding` describing a galaxy: an image, a spectrum plot or catalog text, made from its observation, its :term:`AION prediction` or a sample of AION's predictions. See :doc:`dev/reference`.

   WeMM-Embedding
      Tencent's model that places images, plots and text in one space, so that a picture and a description of it lie close together; text search uses its 9-billion-parameter version, cut to 1,024 dimensions. See :doc:`methods/text-search`.

   whole-mode search
      Search over every slot of each chosen :term:`mode`, ranked from the modes' :term:`token embeddings <token embedding>`. See :doc:`methods/similarity-search`.
