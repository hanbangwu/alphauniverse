Similarity search
=================

You pick a galaxy :math:`q` and a selection: image cells, spectrum windows, catalog values, or any mix. alphaUniverse ranks every other galaxy :math:`g` by how alike AION's prediction at one of its slots is to its prediction at a selected slot of :math:`q`, wherever that slot sits.

Why predictions, not embeddings
-------------------------------

An embedding records which survey and position its token comes from as well as what it shows, so comparing embeddings partly compares which observations two galaxies have. AION predicts every slot of every galaxy, observed or not, over the same codes, so comparing predictions compares only what AION expects at each slot. A galaxy that lacks a selected observation is ranked on AION's prediction of it, and the match list says so.

.. raw:: html
   :file: ../figures/similarity-search.svg

Slot vectors
------------

AION turns each :term:`code` into a vector of 768 numbers before reading it, with one table of such vectors for each kind of token: each image survey, each spectrum survey, each catalog value and the redshift. Each of these is an AION modality. A :term:`slot vector` weights its modality's table by the slot's prediction:

.. math::

   v_{g,s} = \frac{\sum_t p_{g,s}(t)\, e_t}{\lVert \sum_t p_{g,s}(t)\, e_t \rVert}.

Two slots are compared by the :term:`cosine similarity` of their vectors, only within one AION modality: the tables of two modalities are unrelated.

The score
---------

With :math:`S` the selected slots and :math:`A(s)` the slots of :math:`g` in the AION modality of slot :math:`s`, a galaxy scores its best match to any selected slot:

.. math::

   \text{score}(g) = \max_{s \in S} \max_{s' \in A(s)} v_{q,s} \cdot v_{g,s'}.

Every slot is compared with every slot of the other galaxy's image, spectrum or catalog value, so a feature is found wherever it sits, and each selected slot matches on its own. Each mode's score is the same maximum over its selected slots.

Searching part of the slots
---------------------------

Comparing a slot with every slot of every galaxy reads 17,369 × 576 vectors for one image survey. Instead, each AION modality's :math:`N` slot vectors are split into :math:`K = \lfloor 4\sqrt{N} \rfloor` clusters by spherical k-means, which places each cluster's center, its centroid, at the normalized mean of its vectors, and each vector in the cluster of its most similar centroid :cite:p:`jegou2011product`. This is an :term:`inverted file index`. A search compares each selected slot with the centroids, keeps its 16 most similar, and compares it with the slots in those clusters only. A galaxy none of whose slots are in them is not ranked, so a search can return fewer matches than asked for.

Maps
----

At one slot the agreement is the *overlap*, the probability that a code drawn from each prediction is the same :cite:p:`jebara2004probability`:

.. math::

   O_s(q, g) = \sum_t p_{q,s}(t)\, p_{g,s}(t).

An overlap is at most the query's most probable code, :math:`\hat p_{q,s} = \max_t p_{q,s}(t)`. Each match's **map** shows, at every slot :math:`c` of a selected image or spectrum, :math:`\max_{s \in S} O(p_{q,s}, p_{g,c}) / \hat p_{q,s}`, the best agreement of that slot with any selected slot, and elsewhere :math:`O_c(q, g) / \hat p_{q,c}`.

Whole modes
-----------

A :term:`whole-mode search` selects every slot of each chosen mode and adds the log overlaps of the mode's slots:

.. math::

   T_m(g) = \sum_{s} \log O_s(q, g).

It reads :math:`T_m` from a precomputed summary of every pair of galaxies, which matches it up to a constant. So that 576 image cells do not outweigh one redshift, each mode's :math:`T_m` is standardized over all galaxies and the :math:`M` modes are averaged:

.. math::

   \text{score}(g) = \frac{1}{M} \sum_{m=1}^{M}
   \frac{T_m(g) - \langle T_m \rangle}{\sigma(T_m)}.

With **Any position**, an image or spectrum slot keeps its best overlap with any slot of the other galaxy's image or spectrum, :math:`\max_{s'} \log O(p_{q,s}, p_{g,s'})` :cite:p:`khattab2020colbert`. Each match shows each mode's standardized score divided by :math:`M`, its contribution, so the contributions sum to the score.
