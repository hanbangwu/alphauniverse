How-to guides
=============

Every command runs from the repository root and needs `uv <https://docs.astral.sh/uv/>`_.

Build the dataset and the artifacts
-----------------------------------

The dataset is built outside the deployed pipeline:

.. code-block:: sh

   uv run --group dataset python -m scripts.alphauniverse_cosmos

The library's build, on the machine it runs on, builds the library's products into ``ALPHAUNIVERSE_DATA_DIR`` (``artifacts`` by default) from the dataset at ``DATASET_REVISION``; the AION steps need a GPU. A step runs when any of its products is missing or an earlier step ran, so a stopped build resumes; ``fresh`` empties the directory first, which reruns every step and is needed after a change to a build step. Given a Hugging Face dataset repository, it then uploads the directory there in one commit, which needs a token with write access, from ``HF_TOKEN`` or a login:

.. code-block:: sh

   uv run hf auth login
   uv run --extra build python -c "from alphauniverse.build import build; build('hanbangwu/alphauniverse')"

On Modal, ``generate_artifacts`` runs the same build on an L4 into ``/cache/artifacts`` on the volume, for up to 24 hours, with the token from the ``huggingface-secret`` secret, which each Modal environment needs. Start it from the checked-out code, detached so that it keeps running after the command returns; ``--repository`` names the repository to upload to, and without it the build only writes to the volume, and ``--fresh`` empties ``/cache/artifacts`` first:

.. code-block:: sh

   uv run modal run --detach --env dev -m modal_app::generate_artifacts --fresh --repository hanbangwu/alphauniverse

Text artifacts are not keyed by text model: after changing ``WEMM``, move ``text_views``, ``text_views_held_out``, ``text_regression``, ``text_bases``, ``text_vectors`` and ``text_query_mean`` aside before rerunning ``generate_text_views``, ``train_text_regression`` and ``generate_text_vectors``, or new views are mixed with old ones.

``generate_artifacts`` writes to the volume production serves from. To build into the ``dev`` Modal environment instead, which has its own app, volume and secrets, add ``--env dev`` after ``modal run``.

Convert artifacts to Arrow and safetensors
------------------------------------------

Artifacts built before the switch from NumPy, Parquet and ``torch.save`` files are rewritten on a volume by ``scripts/convert_artifacts.py``, without recomputing anything; it skips artifacts already converted and keeps the old files, so the deployed app keeps reading them until the next deploy:

.. code-block:: sh

   uv run modal run --env dev -m scripts.convert_artifacts

Run the tests and linters
-------------------------

.. code-block:: sh

   uv run --group build pytest
   uv run ruff check src benchmarks scripts tests modal_app.py
   uv run ruff format src benchmarks scripts tests modal_app.py

Tests need no Modal, GPU or network.

Run a benchmark
---------------

Each benchmark runs on the machine it starts on, against the artifacts in ``ALPHAUNIVERSE_DATA_DIR``:

.. code-block:: sh

   uv run --group build python -m benchmarks.search.search_performance                     # --runs, default 30
   uv run --group build python -m benchmarks.search.search_quality                         # --sample, default 1000
   uv run --group build python -m benchmarks.query_maps.query_map_performance              # --runs, default 30
   uv run --group build python -m benchmarks.mode_search.mode_search_performance           # --runs, default 30
   uv run --group build python -m benchmarks.mode_search.token_embedding_quality
   uv run --group build python -m benchmarks.mode_search.retrieval_quality
   uv run --group build python -m benchmarks.predictions.aion_prediction_quality
   uv run --group build python -m benchmarks.predictions.compression_quality               # --sample 1024, --queries 200, --modes every mode
   uv run --group build python -m benchmarks.text_search.text_search_quality
   uv run --group build python -m benchmarks.text_search.text_search_performance           # --runs, default 30

or on Modal, against ``/cache/artifacts`` on the volume, with the same options:

.. code-block:: sh

   uv run --group build modal run -m benchmarks.modal_app::search_quality --sample 1000

Each writes its report to ``docs/benchmarks/<script>.json``.

Build this documentation
------------------------

.. code-block:: sh

   uv run --group docs make -C docs html

The site is written to ``docs/_build/html``. Any warning fails the build, as it does in CI. The benchmark pages read the reports relative to ``docs/``, so build from the Makefile.
