How-to guides
=============

Every command runs from the repository root and needs `uv <https://docs.astral.sh/uv/>`_; the web app also needs `bun <https://bun.sh>`_.

Run the site locally
--------------------

Download the library's products into ``artifacts``, add the server's, then serve the API from them and the web app, which reaches ``http://127.0.0.1:8000`` through Vite's ``/api`` proxy:

.. code-block:: sh

   uv run hf download hanbangwu/alphauniverse --repo-type dataset --local-dir artifacts
   ACCESS_PASSWORD=local uv run fastapi dev server/main.py
   cd web && bun install && bun run dev

Enter the same password at ``/login``. The server's products (``properties`` and the points) are not on Hugging Face; copy them from the volume into ``ALPHAUNIVERSE_SERVER_DIR``. The API reads the Hugging Face dataset (24.33 GB at the pinned revision). The first text search downloads WeMM-Embedding.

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

The server's map artifacts are built on Modal, from the library's artifacts at ``/cache``, which ``generate_artifacts`` does not write, into ``ALPHAUNIVERSE_SERVER_DIR`` (``ALPHAUNIVERSE_DATA_DIR`` by default); see :doc:`reference` for what each writes:

.. code-block:: sh

   uv run modal run modal_app.py::generate_properties
   uv run modal run modal_app.py::generate_maps
   uv run modal run modal_app.py::generate_projections

Each benchmark first builds the files only benchmarks read that the volume lacks; delete them to rebuild.

A failed server job leaves its artifacts incomplete; rerun it. Text artifacts are not keyed by text model: after changing ``WEMM``, move ``text_views``, ``text_views_held_out``, ``text_regression``, ``text_bases``, ``text_vectors`` and ``text_query_mean`` aside before rerunning ``generate_text_views``, ``train_text_regression`` and ``generate_text_vectors``, or new views are mixed with old ones, and delete ``pairs_image`` and ``pairs_spectrum``, which hold the text model's embeddings that ``text_search_quality`` scores queries against and rebuilds.

These commands write to the volume production serves from. To build into the ``dev`` Modal environment instead, which has its own app, volume and secrets, add ``--env dev`` after ``modal run``.

Convert artifacts to Arrow and safetensors
------------------------------------------

Artifacts built before the switch from NumPy, Parquet and ``torch.save`` files are rewritten on a volume by ``scripts/convert_artifacts.py``, without recomputing anything; it skips artifacts already converted and keeps the old files, so the deployed app keeps reading them until the next deploy:

.. code-block:: sh

   uv run modal run --env dev -m scripts.convert_artifacts

Preview a branch
----------------

Run the CI/CD workflow by hand on the branch to deploy it to the ``dev`` app:

.. code-block:: sh

   gh workflow run ci-cd.yml --ref <branch>

The branch's Vercel preview then calls that app.

Update the API schema
---------------------

After changing a route or response model in ``server/main.py`` or a module's ``routes.py``:

.. code-block:: sh

   uv run python -m scripts.openapi
   cd web && bun run check

The first regenerates ``web/openapi.json``; the second regenerates the web app's client from it and typechecks.

Run the tests and linters
-------------------------

.. code-block:: sh

   uv run --group build pytest
   uv run ruff check src server benchmarks scripts tests modal_app.py
   uv run ruff format src server benchmarks scripts tests modal_app.py
   uv run lint-imports
   cd web && bun run lint && bun run check

Tests need no Modal, GPU or network. Each run replaces ``.fixtures`` with the fixture.

Run a benchmark
---------------

.. code-block:: sh

   uv run modal run -m benchmarks.library.search.search_performance                            # --runs, default 30
   uv run modal run -m benchmarks.library.search.search_quality                                # --sample, default 1000
   uv run modal run -m benchmarks.server.backend_performance                                  # --runs, default 30
   uv run modal run -m benchmarks.server.projection.build.projection_quality
   uv run modal run -m benchmarks.library.text_search.text_search_quality                      # --half, default development, or sealed
   uv run modal run -m benchmarks.library.text_search.text_search_sheet                        # --out, default text_search_sheet.html; --earlier, an earlier sheet's .json
   uv run --group build modal run -m benchmarks.library.predictions.build.compression_quality  # --sample 1024, --queries 200, --modes every mode
   uv run modal run -m benchmarks.library.predictions.build.token_embedding_quality
   uv run --group build modal run -m benchmarks.library.predictions.build.aion_prediction_quality
   uv run modal run -m benchmarks.library.predictions.build.aion_prediction_embedding_quality
   uv run --group build modal run -m benchmarks.library.predictions.build.retrieval_quality
   uv run --group build modal run -m benchmarks.library.predictions.build.redshift_quality
   uv run --group build modal run -m benchmarks.server.projection.build.neighbor_quality

Each writes its report to ``docs/benchmarks/<script>.json``.

From GitHub, start the Benchmark workflow from the Actions tab, pick a branch, a script and optionally its flags. The report is the run's artifact; the workflow does not commit it. A job past six hours stops without a report.

Build this documentation
------------------------

.. code-block:: sh

   uv run --group docs make -C docs html

The site is written to ``docs/_build/html``. Any warning fails the build, as it does in CI. The benchmark pages read the reports relative to ``docs/``, so build from the Makefile.
