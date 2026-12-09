Reference
=========

How it fits together
--------------------

Library code reads and writes each artifact only through that artifact's interface, a ``Protocol`` that returns the data as stored (for example ``alphauniverse.predictions.store.Predictions``); its file implementation keeps it in ``alphauniverse.config.BUILD_DIR``, from ``ALPHAUNIVERSE_DATA_DIR`` (``artifacts`` by default), where it appears only once written in full, so changing ``DATASET_REVISION`` overwrites them. :func:`alphauniverse.build.build` runs its steps in order; on Modal, ``generate_artifacts`` in ``modal_app.py`` runs it into ``/cache/artifacts`` on a volume, started by hand.

=================================== =========================================== =========================================
Job                                 Reads                                       Writes
=================================== =========================================== =========================================
generate_embeddings                 the dataset                                 encoded, tokens
generate_predictions                tokens                                      probabilities, probability_basis
generate_token_grams                probabilities, probability_basis            token_gram_<mode>,
                                                                                token_gram_<mode>_anywhere
generate_token_embeddings           token_gram_<mode>,                          token_embedding_<mode>,
                                    token_gram_<mode>_anywhere                  token_embedding_<mode>_anywhere
generate_aion_predictions           probabilities, probability_basis            aion_prediction_<mode>
generate_joint_embedding            token_embedding_<mode>,                     joint_embedding
                                    token_embedding_<mode>_anywhere
generate_text_views                 the dataset, tokens, probabilities,         text_views, text_views_held_out
                                    probability_basis, aion_prediction_<mode>
train_text_regression               the dataset, tokens, probabilities,         text_regression, text_bases,
                                    probability_basis, aion_prediction_<mode>,  text_views, text_views_held_out
                                    joint_embedding, text_views,
                                    text_views_held_out
generate_text_vectors               text_regression, text_bases,                text_vectors, text_query_mean
                                    joint_embedding
generate_slot_index                 probabilities, probability_basis            slot_master_menu,
                                                                                slot_menus_<modality>
generate_whole_mode_index           probabilities, probability_basis            whole_mode_master_menu,
                                                                                whole_mode_menus_<modality>
=================================== =========================================== =========================================

Every artifact with one row per galaxy holds them in dataset row order, and every reader relies on it without checking, so a build directory must come from one complete run. Each job commits the volume before it returns. The model and codecs load from the latest commit of ``polymathic-ai/aion-base``. Each spectrum reaches the codec followed by one masked sample at wavelength 99,999 with zero flux and inverse variance, which gives the tokens of the codec on AION's ``main`` branch: it pads every spectrum with such samples, to 7,808 for DESI and 4,800 for SDSS, and only the first affects the tokens. AION 0.0.2 does not pad.

Features in code
----------------

``src/alphauniverse/`` is the library: ``dataset``, ``encoding``, ``predictions``, ``search`` and ``text_search``, each with a ``build`` package for the artifacts search reads, ``config.py``, ``library.py`` with the public API and ``build.py``, which runs every build step in order.

=========================== ========================================
Feature                     Code
=========================== ========================================
Slot-level search           ``alphauniverse.search_by_slot``
Whole-mode search           ``alphauniverse.search_by_mode``
Query map                   ``alphauniverse.saliency``
Text search                 ``alphauniverse.search_by_text``
=========================== ========================================

A :term:`slot-level search` runs ``alphauniverse.search.slot_level_search.search`` and draws its maps with the overlap code in ``search/pql.py``. Each AION modality has its own index (``config.AION_MODALITIES``): one per image or spectrum survey and one per catalog value and the redshift, 30 in all. ``generate_slot_index`` weights each modality's ``token_emb`` table, rounded to ``float16``, by every slot's dense prediction, clusters the unit vectors with spherical ``faiss.Kmeans`` on a random sample of at most 256 vectors per cluster, on the GPU when there is one, and assigns every vector to its nearest centroid. A search computes its selected slots' vectors from the local ``probabilities`` and the master menu's tables, probes the ``PROBED_CLUSTERS`` (16) nearest centroids of each, and reads only those clusters' rows.

A :term:`whole-mode search` runs ``alphauniverse.search.whole_mode_search.search`` over the same 30 AION modalities. ``generate_whole_mode_index`` averages each galaxy's slot embeddings in each modality without normalizing, clusters their directions as ``generate_slot_index`` does, and stores the unnormalized means. A search takes the query galaxy's means from the local ``probabilities`` and the slot master menu's tables, probes 16 centroids per modality, and scores the clusters read by cosine similarity, keeping each galaxy's best over the modalities.

Artifacts
---------

``encoded`` and ``tokens`` share one layout: an ``object_id`` column, the galaxy's Legacy Survey ``object_id``, and one cell per token survey and the redshift (a list of 768-dimensional ``float16`` embeddings, or of ``uint32`` token ids for ``tokens``, null where unmatched). Within an image cell the image tokens come first, then the survey's catalog values; a spectrum cell leads with its normalization token. The library's tables, these two included, are Lance datasets, keyed by an ``object_id`` column, which readers read by column or by row without reading the rest; a galaxy's array is a nested fixed-size list, which converts to a NumPy array without a copy. A table written in batches holds fragments of at least ``config.FRAGMENT_BYTES`` (1 GiB) of batches, the last excepted, committed together once every batch is written. Arrays that are not one row per galaxy are safetensors files, whose galaxy rows follow ``tokens``.

.. autofunction:: alphauniverse.config.store_schema
   :no-index:

``probabilities`` is a table of AION's predictions at every slot, which full scans read in batches of ``config.PREDICTION_BATCH`` (256) galaxies. Image tokens keep their 64 most probable codes with their probabilities, the mass beyond the first 16 and the mass beyond all 64; search reads each galaxy's 16 most probable and spreads the rest evenly over the other codes, but the query galaxy's full 64; catalog values and the redshift keep every probability; spectrum tokens keep 256 coefficients on a per-survey PCA basis, quantized to 8 bits as ``offset + code × step``.

.. autodata:: alphauniverse.config.PREDICTIONS
   :no-index:
   :no-value:

``probability_basis`` is a safetensors file of each spectrum survey's mean (``float64``, 1024) and top 256 eigenvectors (``float64``, 256 × 1024) of the spectrum token probabilities; a token's distribution is ``mean + coefficients @ directions``. ``generate_predictions`` fits the coefficients against it in ``float64``, and every later prediction must too; search decodes them in ``float32``.

``token_gram_<mode>`` and ``token_gram_<mode>_anywhere`` are safetensors files holding ``gram``, a galaxies × galaxies ``float32`` :term:`Gram matrix`: one for each mode at the same place, and one for each image and spectrum mode at any position. Entry :math:`(q, g)` is :math:`\sum_s \log O_s(q, g)` over every slot of the mode, with :math:`O_s` the overlap of :doc:`/methods/search` (at any position, each slot's best over the other galaxy's slots) and every galaxy read as search reads the query galaxy, so a same-place matrix is symmetric up to rounding. The products run in TF32 with float32 accumulation. The app does not read them.

``token_embedding_<mode>`` and ``token_embedding_<mode>_anywhere`` are safetensors files of :term:`token embeddings <token embedding>`, one per Gram matrix :math:`K`. With :math:`K_c` the matrix less its row and column means, and :math:`s` and :math:`V` its top 1,024 singular values and right singular vectors: ``queries`` is :math:`K_c V s^{-1/2}` and ``galleries`` is :math:`V s^{1/2}`, galaxies × 1,024 ``float32`` each; ``offsets`` holds :math:`K`'s column means, in ``float32``; ``singular_values`` holds all of :math:`K_c`'s in ``float64``, as square roots of :math:`K_c^\top K_c`'s eigenvalues, so values below about :math:`10^{-8}` of the largest are rounding error. ``queries[q] @ galleries.T + offsets`` ranks the galaxies as row :math:`q` of :math:`K` does, exactly at full rank. A new query's row :math:`k` of scores against every galaxy has the query vector :math:`(k - \bar k - o + \bar o)\, V s^{-1/2}`, with :math:`o` the offsets; for a galaxy's own row this is its stored query vector.

``aion_prediction_<mode>`` is a table of every galaxy's :term:`AION prediction` in the mode, ``prediction``, ``float32``, one row per galaxy, observed in the mode or not. An image AION prediction is AION's codec decoding of the expected latent at every cell, :math:`\sum_t p_{g,s}(t)\, z(t)` with the mass beyond the stored codes spread evenly over the rest of the vocabulary, 4 Legacy Survey or 5 HSC bands × 96 × 96 px in the survey's flux units: the job decodes every band in Legacy Survey units and multiplies HSC's by :math:`10^{1.8}`, the inverse of the codec's scaling from HSC's zero point of 27. A spectrum AION prediction is the decoding of the expected latent at every spectral window without the normalization token, 8,704 values on the codec's grid from 3,500 Å in 0.8 Å steps: a shape, since the normalization token is not predicted. A catalog value's or the redshift's AION prediction is the median of its predicted distribution over the codec's bins, each at the value AION decodes it to, its upper edge. The open top bin takes its lower edge instead: AION decodes it to the largest value in the codec's sample of its training data (1.9 × 10⁹ nmgy for ``FLUX_Z``) or to no value. Bins past it decode to no value and are skipped. Decoding runs in IEEE float32.

``text_views`` is a table of parts of 4,000 :term:`views <view>` each, part ``n`` its fragment ``n``, drawn from the galaxies outside text search's held-out set: the 30% held out of the text maps and the prototype's 143, which leaves 12,058. A view has one of 26 types: the observation, the :term:`AION prediction` or a sample in each :term:`mode`, or one of 5 combinations of modes in a single input. Each part draws its (galaxy, view type) pairs from its own seed, weighted 1 per AION prediction, observation and combination, 4 per image or spectrum sample and 8 per catalog sample. A sample draws every slot's token from AION's stored distribution, the mass beyond an image cell's stored codes spread evenly over the rest, and decodes it with the mode's codec. An image is turned by one of its 8 rotations and reflections; a spectrum is smoothed by a Gaussian of σ = 1, 2 or 3 px and plotted at 1,680 × 384 px over the survey's observed range, its flux axis from the 0.5th to the 99.9th percentile with 10% padding; catalog values are written one ``COLUMN: value`` line each, shuffled, at 3, 4 or 5 significant figures. A combination draws each member as observation, aion_prediction or sample, the observation only where one exists. A rerun keeps the parts already written, so a stopped job resumes. ``view_type`` is the type's position in ``alphauniverse.config.VIEW_TYPES``:

.. autodata:: alphauniverse.config.TEXT_VIEWS
   :no-index:
   :no-value:

``text_views_held_out`` holds the views ``train_text_regression`` checks the regression against: one of every type available to each of 500 :term:`held out` galaxies, the prototype's 143 among them, drawn from a random stream of their own, in the schema of ``text_views``.

``text_bases`` is a safetensors file of the coordinates ``train_text_regression`` fits on the first round of ``text_views``. Per view type, ``mean`` is the mean of its embeddings (26 × 1,024), and a 128-component PCA of its mean-subtracted unit embeddings gives ``components`` (26 × 128 × 1,024), ``center`` (26 × 1,024) and ``scale`` (26 × 128), each component's standard deviation, raised to at least a tenth of the type's median so that no target is divided by a near-zero spread; a type with fewer than 128 views in the round takes its PCA from its mode's three types together. ``offset`` and ``projection`` whiten ``joint_embedding`` to 256 components over the training galaxies. ``text_regression`` holds the regression's weights, its ``state_dict``: a network that predicts a view's 128 coefficients from its type and the whitened joint embedding, trained by squared error. In training, each of the joint embedding's 11 blocks is dropped with probability 0.3, and all of them with probability 0.1. It first runs ``generate_text_views`` for 200 parts and the held-out views, then trains on all 800,000 stored views for 111,000 steps of 512 views each, drawn so that every view type a galaxy has is as likely as any other, and keeps an exponential moving average of its weights, which it stores at the end. Every 6,000 steps it logs the training loss and the :term:`identification` of the held-out views, scoring each by its dot product with a galaxy's prediction for the view's type; neither decides when to stop. Its final report, which adds the identification of the prototype's galaxies and with each mode's blocks dropped or alone, goes to Weights & Biases and the job's log.

``text_vectors`` is a table whose ``vectors`` are ``float32``, galaxies × 7 modes × 1,024: for each galaxy and mode, the sum over view types :math:`k` that need the mode of :math:`\bar e_{g,k} / (26\,|M_k|)` (:doc:`/methods/text-search`), with :math:`\bar e_{g,k}` the regression's prediction with every block of the joint embedding present: its coefficients times ``scale``, through ``components``, plus ``center``. Summed over modes, a galaxy's row is its mean prediction; the app sums it in batches on the first text search and reads the matches' rows for their contributions. ``text_query_mean`` is a safetensors file whose ``query_mean`` is the mean WeMM-Embedding embedding of the 10,080 generic queries, each embedded after the search prefix as every query is (``float32``, 1,024), which every query has subtracted before scoring. WeMM-Embedding loads with the tokenizer normalizer its repository ships, which current ``transformers`` drops, and on a GPU in bfloat16 with flash attention from the kernels hub.

``joint_embedding`` is a table whose ``embedding`` is every galaxy's :term:`joint embedding` from its token embeddings, galaxies × 2,816 ``float32``: the 11 blocks' 256 columns each, in ``GRAM_NAMES`` order, so any block can be taken alone.

``slot_master_menu`` is a safetensors file holding, for each AION modality ``<modality>`` (its token key, such as ``tok_image``), ``<modality>_centroids`` (clusters × 768) and ``<modality>_embedding``, AION's token embedding table (vocabulary × 768), both ``float16``. ``slot_menus_<modality>`` is a table of rows in centroid order, each with its cluster in ``cluster`` (``int32``), which a BTREE scalar index locates. Each row holds a galaxy's row, its slot in the mode and its unit slot vector in ``float16``:

.. autodata:: alphauniverse.search.store.SLOT_MENU
   :no-index:
   :no-value:

``whole_mode_master_menu`` holds each AION modality's ``<modality>_centroids`` (clusters × 768, ``float16``). ``whole_mode_menus_<modality>`` has the same layout as the slot menus, each row a galaxy's row and its unnormalized mean vector in ``float16``:

.. autodata:: alphauniverse.search.store.WHOLE_MODE_MENU
   :no-index:
   :no-value:

Unlike the other artifacts, the library reads these four from the ``hanbangwu/alphauniverse`` dataset at ``config.INDEX_REVISION``, never from ``BUILD_DIR``: the master menus through ``fsspec``, and the menus through Lance's ``hf://`` reader, which filters on ``cluster`` and reads only the rows of the clusters a search probes.

Tests and CI
------------

``tests/`` repeats the folders of the code each file tests, so ``tests/library/search/test_pql.py`` tests ``src/alphauniverse/search/pql.py``. Tests check behavior, not result quality, which benchmarks measure. Tests replace each artifact's file implementation with an in-memory fake from ``tests/products.py`` and give the code under test the inputs it reads; ``tests/library/test_config.py`` checks that each file implementation reads back what its fake holds for the same input. AION and its codecs run at random weights; no test downloads weights. WeMM-Embedding and the observed views of ``generate_text_views`` are untested, and ``generate_token_grams`` is tested on the CPU in float32 rather than TF32.

Continuous integration lints and tests every pull request and builds these docs with warnings as errors. The Benchmark workflow, started by hand, runs on Modal either every speed benchmark with asv, attaching asv's results to the run, or one quality benchmark, which logs its measurements to W&B.
