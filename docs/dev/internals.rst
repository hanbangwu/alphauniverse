Internals
=========

How it fits together
--------------------

Library code reads and writes each artifact only through that artifact's interface, a ``Protocol`` that returns the data as stored (for example ``alphauniverse.predictions.store.Predictions``); its file implementation keeps it under a root, a local directory or an ``fsspec`` URL, Lance tables through Lance's reader and safetensors arrays through ``fsspec``. :class:`alphauniverse.data.Data` holds the products the library reads at runtime, rooted at the Hugging Face repository the environment names; :class:`alphauniverse.build.Build` holds every product, rooted at the build's local output directory, and the dataset they are built from, and each build step takes it. A product appears only once written in full. :func:`alphauniverse.build.build` runs its steps in order; on Modal, ``generate_artifacts`` in ``modal_app.py`` runs it, started by hand.

.. autofunction:: alphauniverse.build.build

=================================== =========================================== =========================================
Job                                 Reads                                       Writes
=================================== =========================================== =========================================
generate_embeddings                 the dataset                                 encoded, tokens
generate_predictions                tokens                                      probabilities, probability_basis
generate_aion_predictions           probabilities, probability_basis            aion_prediction_<mode>
generate_slot_index                 probabilities, probability_basis            slot_master_menu,
                                                                                slot_menus_<modality>
generate_whole_mode_index           probabilities, probability_basis            whole_mode_master_menu,
                                                                                whole_mode_menus_<modality>
train_text_projector                the dataset, tokens, probabilities,         text_projector,
                                    probability_basis, aion_prediction_<mode>,  text_views, text_views_held_out
                                    whole_mode_master_menu,
                                    whole_mode_menus_<modality>
generate_text_index                 text_projector,                             text_master_menu, text_menus_all
                                    whole_mode_master_menu,
                                    whole_mode_menus_<modality>
=================================== =========================================== =========================================

Every artifact with one row per galaxy holds them in dataset row order, and every reader relies on it without checking, so a build directory must come from one complete run. Each job commits the volume before it returns. The model and codecs load from the latest commit of ``polymathic-ai/aion-base``. Each spectrum reaches the codec followed by one masked sample at wavelength 99,999 with zero flux and inverse variance, which gives the tokens of the codec on AION's ``main`` branch: it pads every spectrum with such samples, to 7,808 for DESI and 4,800 for SDSS, and only the first affects the tokens. AION 0.0.2 does not pad.

Features in code
----------------

``src/alphauniverse/`` is the library: ``encoding``, ``predictions``, ``search`` and ``text_search``, each with an ``artifacts`` package for the artifacts search reads, ``config.py``, ``library.py`` with the public API and ``build.py``, which runs every build step in order.

=========================== ========================================
Feature                     Code
=========================== ========================================
Slot-level search           ``alphauniverse.search_by_slot``
Whole-mode search           ``alphauniverse.search_by_mode``
Text search                 ``alphauniverse.search_by_text``
=========================== ========================================

A :term:`slot-level search` runs ``alphauniverse.search.slot_level_search.search`` and draws its maps with the overlap code in ``search/pql.py``. Each AION modality has its own index (``config.AION_MODALITIES``): one per image or spectrum survey and one per catalog value and the redshift, 30 in all. ``generate_slot_index`` weights each modality's ``token_emb`` table, rounded to ``float16``, by every slot's dense prediction, clusters the unit vectors with spherical ``faiss.Kmeans`` on a random sample of at most 256 vectors per cluster, on the GPU when there is one, and assigns every vector to its nearest centroid. A search computes its selected slots' vectors from the local ``probabilities`` and the master menu's tables, probes the ``PROBED_CLUSTERS`` (16) nearest centroids of each, and reads only those clusters' rows.

A :term:`whole-mode search` runs ``alphauniverse.search.whole_mode_search.search`` over the same 30 AION modalities. ``generate_whole_mode_index`` averages each galaxy's slot embeddings in each modality without normalizing, clusters their directions as ``generate_slot_index`` does, and stores the unnormalized means. A search takes the query galaxy's means from the local ``probabilities`` and the slot master menu's tables, probes 16 centroids per modality, and scores the clusters read by cosine similarity, keeping each galaxy's best over the modalities.

Artifacts
---------

``encoded`` and ``tokens`` share one layout: an ``object_id`` column, the galaxy's Legacy Survey ``object_id``, and one cell per token survey and the redshift (a list of 768-dimensional ``float16`` embeddings, or of ``uint32`` token ids for ``tokens``, null where unmatched). Within an image cell the image tokens come first, then the survey's catalog values; a spectrum cell leads with its normalization token. The library's tables, these two included, are Lance datasets, keyed by an ``object_id`` column, which readers read by column or by row without reading the rest; a galaxy's array is a nested fixed-size list, which converts to a NumPy array without a copy. A table written in batches holds fragments of at least ``config.FRAGMENT_BYTES`` (1 GiB) of batches, the last excepted, committed together once every batch is written. Arrays that are not one row per galaxy are safetensors files, whose galaxy rows follow ``tokens``.

.. autofunction:: alphauniverse.config.store_schema
   :no-index:

``probabilities`` is a table of AION's predictions at every slot, which full scans read in batches of ``config.PREDICTION_BATCH`` (256) galaxies. Every read names its columns: ``config.QUERY_COLUMNS`` lists those that hold a mode's predictions in full, and ``config.MATCH_COLUMNS`` the fewer that a match is compared by. Image tokens keep their 64 most probable codes with their probabilities, the mass beyond the first 16 and the mass beyond all 64; search reads each galaxy's 16 most probable and spreads the rest evenly over the other codes, but the query galaxy's full 64; catalog values and the redshift keep every probability; spectrum tokens keep 256 coefficients on a per-survey PCA basis, quantized to 8 bits as ``offset + code × step``.

.. autodata:: alphauniverse.config.PREDICTIONS
   :no-index:
   :no-value:

``probability_basis`` is a safetensors file of each spectrum survey's mean (``float64``, 1024) and top 256 eigenvectors (``float64``, 256 × 1024) of the spectrum token probabilities; a token's distribution is ``mean + coefficients @ directions``. ``generate_predictions`` fits the coefficients against it in ``float64``, and every later prediction must too; search decodes them in ``float32``.

``text_views`` is a table of 1,000,000 :term:`views <view>`, appended in parts of 4,000, drawn from the 16,869 galaxies outside text search's 500 :term:`held out` galaxies, a seeded random choice. A view has one of 90 types: the observation, the :term:`AION prediction` or a sample in each of the 30 :term:`AION modalities <AION modality>`, the observation only where the survey observed the galaxy and, for a catalog column, has a finite value. Each part draws its (galaxy, view type) pairs from its own seed, weighted 1 per AION prediction and observation, 4 per image or spectrum sample and 8 per catalog column or redshift sample. A sample draws every slot's token from AION's stored distribution, the mass beyond an image cell's stored codes spread evenly over the rest, and decodes it with the mode's codec. An image is turned by one of its 8 rotations and reflections; a spectrum is smoothed by a Gaussian of σ = 1, 2 or 3 px and plotted at 1,680 × 384 px over the survey's observed range, its flux axis from the 0.5th to the 99.9th percentile with 10% padding; a catalog column or the redshift is written as one ``COLUMN: value`` line at 3, 4 or 5 significant figures. ``view_type`` is the type's position in ``alphauniverse.config.VIEW_TYPES``:

.. autodata:: alphauniverse.config.TEXT_VIEWS
   :no-index:
   :no-value:

``text_views_held_out`` holds the views ``train_text_projector`` checks the projector against: one of every type available to each held-out galaxy, drawn from a random stream of their own, in the schema of ``text_views``.

``text_projector`` holds the projector's weights, its ``state_dict``: a network that predicts a view's mean-subtracted, unit WeMM-Embedding embedding (1,024) from its type and the galaxy's mean vector in the type's AION modality, read back from the whole-mode index and standardized with that modality's mean and root-mean-square spread over the training galaxies, which it stores as ``offset`` and ``scale``. Each type's mean embedding comes from all of ``text_views``. It first runs ``generate_text_views``, then trains by squared error on all 1,000,000 stored views, read back in batches, for 100,000 steps of 512 views each, drawn so that every view type a galaxy has is as likely as any other, and keeps an exponential moving average of its weights, which it stores at the end. Its final report, the :term:`identification` of the held-out views, scoring each by its dot product with a galaxy's prediction for the view's type, is printed and goes to Weights & Biases.

``text_master_menu`` is a safetensors file holding ``all_centroids`` (clusters × 1,024, ``float16``) and ``query_mean``, the mean WeMM-Embedding embedding of the 10,080 generic queries, each embedded after the search prefix as every query is (``float32``, 1,024), which every query has subtracted before scoring. ``text_menus_all`` has the layout of the other menus, one row per galaxy and AION modality: the galaxy's :term:`text vector`, the mean of the projector's three kinds' predictions, less the modality's mean over galaxies and divided by the standard deviation of the modality's scores over every galaxy and generic query, in ``float16``. ``modality`` is the AION modality's position in ``alphauniverse.config.MODALITY_MODES``:

.. autodata:: alphauniverse.search.store.TEXT_MENU
   :no-index:
   :no-value:

WeMM-Embedding loads with the tokenizer normalizer its repository ships, which current ``transformers`` drops, and on a GPU in bfloat16 with flash attention from the kernels hub.

``slot_master_menu`` is a safetensors file holding, for each AION modality ``<modality>`` (its token key, such as ``tok_image``), ``<modality>_centroids`` (clusters × 768) and ``<modality>_embedding``, AION's token embedding table (vocabulary × 768), both ``float16``. ``slot_menus_<modality>`` is a table of rows in centroid order, each with its cluster in ``cluster`` (``int32``), which a BTREE scalar index locates. Each row holds a galaxy's row, its slot in the mode and its unit slot vector in ``float16``:

.. autodata:: alphauniverse.search.store.SLOT_MENU
   :no-index:
   :no-value:

``whole_mode_master_menu`` holds each AION modality's ``<modality>_centroids`` (clusters × 768, ``float16``). ``whole_mode_menus_<modality>`` has the same layout as the slot menus, each row a galaxy's row and its unnormalized mean vector in ``float16``:

.. autodata:: alphauniverse.search.store.WHOLE_MODE_MENU
   :no-index:
   :no-value:

A search reads a master menu whole, and from the menus, which filter on ``cluster``, only the rows of the clusters it probes.

Tests and CI
------------

``tests/`` repeats the folders of the code each file tests, so ``tests/library/search/test_pql.py`` tests ``src/alphauniverse/search/pql.py``. Tests check behavior, not result quality, which benchmarks measure. Tests replace each artifact's file implementation with an in-memory fake from ``tests/products.py`` and give the code under test the inputs it reads; ``tests/library/test_config.py`` checks that the file implementations with significant logic of their own read back what their fakes hold for the same input, and that tables are written whole and in order. AION and its codecs run at random weights, built from the configs of ``polymathic-ai/aion-base``; no test downloads weights. WeMM-Embedding and the observed views of ``generate_text_views`` are untested.

Continuous integration lints and tests every pull request and builds these docs with warnings as errors. Read the Docs builds and publishes them from ``.readthedocs.yaml`` on every push, with the ``docs`` dependency group. The Benchmark workflow, started by hand, runs on Modal either every speed benchmark with asv, attaching asv's results to the run, or one quality benchmark, which logs its measurements to W&B.
