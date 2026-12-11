---
paths:
  - "tests/**/*"
---

# Tests

- `tests/` tests that the `src/alphauniverse/` code behaves as expected, and nothing else. How good the results are (search, predictions, text search) is for benchmarks, which have no tests. The suite is hermetic: no Modal, no production artifacts, and no network beyond the AION configs on Hugging Face. Checks on the real artifacts do not belong here.
- There is no shared fixture tree. Tests replace every product's file implementation with its in-memory fake from `tests/products.py` (the `products` fixture, or `using`) and put in the few inputs the code reads. Each file implementation has one contract test in `tests/library/test_config.py` that writes through it and checks it reads back what its fake holds for the same input; only those tests, and the build's empty-directory test, write files.
- One test file per source file, at the same path under `tests/library/` (`src/alphauniverse/search/pql.py` is tested by `tests/library/search/test_pql.py`), testing its functions and loaders directly.
- A module that runs AION or its codecs is tested with them built with random weights from the configs of `polymathic-ai/aion-base` on Hugging Face; no test downloads weights. The suite runs with the `build` extra, as CI runs it.
- A test earns its place by catching a plausible bug in this repository's code that no other test catches. If no such bug comes to mind, do not write it.
- Test what callers rely on: contracts, invariants (ordering, id layout, determinism), agreement with a reference implementation, and regressions. Assert the behavior that matters, not every observable property.
- Do not test a dependency's behavior, _e.g._ `save_pretrained`.
- Take expected values from the inputs the test chose or the artifacts it reads, computed independently of the code under test; do not restate the code's formula.
- Name a test as a sentence stating the behavior: `test_rows_out_of_galaxy_order_are_rejected`.
