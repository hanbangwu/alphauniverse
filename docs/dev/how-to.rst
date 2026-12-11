How-to guides
=============

Every command runs from the repository root and needs `uv <https://docs.astral.sh/uv/>`_.

Build the dataset and the artifacts
-----------------------------------

The dataset is built outside the deployed pipeline:

.. code-block:: sh

   uv run --group dataset python -m scripts.alphauniverse_cosmos

The library's build, on the machine it runs on, runs every step into a local output directory, which must be empty unless ``--fresh`` empties it first; the AION steps need a GPU. It builds from a Hugging Face dataset at ``--source-revision``, its latest when unset. Given ``--upload-to``, it then uploads the directory to that Hugging Face dataset repository in one commit, which needs a token with write access, from ``HF_TOKEN`` or a login:

.. code-block:: sh

   uv run hf auth login
   uv run --extra build python -m alphauniverse.build artifacts hanbangwu/alphauniverse-cosmos --upload-to hanbangwu/alphauniverse

On Modal, ``generate_artifacts`` runs the same build on an L4, for up to 24 hours, with the token from the ``huggingface-secret`` secret, which each Modal environment needs; it takes the same options, and an output directory under ``/cache`` is kept on the volume. Start it from the checked-out code, detached so that it keeps running after the command returns:

.. code-block:: sh

   uv run --extra build modal run --detach --env dev -m modal_app::generate_artifacts --output-dir /cache/build --source hanbangwu/alphauniverse-cosmos --fresh --upload-to hanbangwu/alphauniverse

Leave out ``--env dev`` to run in the production Modal environment, which has its own app, volume and secrets.

Run the tests and linters
-------------------------

.. code-block:: sh

   uv run --extra build pytest
   uv run --extra build ruff check src benchmarks scripts tests modal_app.py
   uv run --extra build ruff format src benchmarks scripts tests modal_app.py

Tests need no Modal or GPU; they download the AION configs from Hugging Face.

Build this documentation
------------------------

.. code-block:: sh

   uv run --extra build make -C docs html

The site is written to ``docs/_build/html``. Any warning fails the build, as it does in CI.
