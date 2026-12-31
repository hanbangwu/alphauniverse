Commands
========

Every command runs from the repository root and needs `uv <https://docs.astral.sh/uv/>`_.

Build the artifacts
-------------------

The library's build, on the machine it runs on, runs every step into a local output directory, which must be empty unless ``--fresh`` empties it first; the AION steps need a GPU. It builds from a Hugging Face dataset at ``--source-revision``, its latest when unset. Given ``--upload-to``, it then uploads the directory to that Hugging Face dataset repository in one commit, which needs a token with write access, from ``HF_TOKEN`` or a login:

.. code-block:: sh

   uv run hf auth login
   uv run --extra build python -m alphauniverse.build artifacts hanbangwu/alphauniverse-cosmos --upload-to hanbangwu/alphauniverse

Run the tests and linters
-------------------------

.. code-block:: sh

   uv run --extra build pytest
   uv run --extra build ruff check src benchmarks tests


Build this documentation
------------------------

.. code-block:: sh

   uv run --group docs make -C docs html

The site is written to ``docs/_build/html``. Any warning fails the build, as it does in CI.
