---
paths:
  - "tests/**/*"
---

# Tests

- Tests verify behavior. They don't benchmark.
- No checks on existing artifacts (but testing the functions that generate them is okay).
- This codebase follows the dependency inversion principle, so utilize the interfaces.
- One test file per source file, at the same path under `tests/library/` (`src/alphauniverse/search/pql.py` is tested by `tests/library/search/test_pql.py`), testing its functions and loaders directly.
- A test earns its place by catching a plausible bug in this repository's code that no other test catches. If no such bug comes to mind, do not write it.
- Assert only behavior that matters and not every observable property.
- Assume all dependencies' behavior are perfect.
- Name a test as a sentence stating the behavior: `test_rows_out_of_galaxy_order_are_rejected`.
