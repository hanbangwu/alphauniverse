---
paths:
  - "src/alphauniverse/source.py"
  - "src/alphauniverse/encoding/store.py"
  - "src/alphauniverse/encoding/build/encode.py"
  - "src/alphauniverse/predictions/store.py"
  - "src/alphauniverse/predictions/build/predictions.py"
  - "src/alphauniverse/predictions/build/aion_predictions.py"
  - "src/alphauniverse/predictions/build/observations.py"
  - "src/alphauniverse/predictions/build/grams.py"
  - "src/alphauniverse/predictions/build/embeddings.py"
  - "src/alphauniverse/text_search/text_search.py"
  - "src/alphauniverse/text_search/build/text_views.py"
  - "src/alphauniverse/text_search/build/text_regression.py"
  - "modal_app.py"
  - "pyproject.toml"
  - "scripts/alphauniverse_cosmos.py"
---

# Pipeline

- A pull request that changes what a build step writes names the steps that must be rerun, in order.
- A change to an artifact's schema updates the tests that put the artifact in as an input and its prose in `docs/dev/reference.rst` together.
- Library code reads and writes each product only through its interface (a `Protocol` next to the module that reads it, with a file implementation rooted at a directory or URL, instanced as a field of `alphauniverse.data.Data` when the runtime reads it and of `alphauniverse.build.Build`), which returns the stored data as it is stored; a build step lists each product it writes under its step in `alphauniverse.build.STEPS`.
- Code that reads an artifact larger than one batch reads it in batches into preallocated arrays, and never holds a second copy of it.
