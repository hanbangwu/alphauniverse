---
paths:
  - "src/alphauniverse/**"
  - "modal_app.py"
  - "scripts/**"
  - "tests/**"
  - ".github/workflows/**"
---

# Docs upkeep

- A change to a file below re-reads the pages in `docs/` it feeds and, in the same pull request, corrects any statement, formula, figure or caption it makes wrong:

  | Code                                                                                                                              | Pages                                                                          |
  | --------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
  | `src/alphauniverse/encoding/artifacts/encode.py`, `src/alphauniverse/predictions/artifacts/predictions.py`, `src/alphauniverse/config.py` | `concepts.rst`, `glossary.rst`, `dev/reference.rst`                            |
  | `src/alphauniverse/predictions/artifacts/aion_predictions.py`                                                                          | `dev/reference.rst`, `glossary.rst`                                            |
  | `src/alphauniverse/predictions/artifacts/observations.py`                                                                             | `dev/reference.rst`, `glossary.rst`                                            |
  | `src/alphauniverse/search/{pql,slot_level_search,whole_mode_search,store}.py`, `src/alphauniverse/search/artifacts/*.py`                          | `methods/search.rst`, `methods/query-maps.rst`, `dev/reference.rst` |
  | `src/alphauniverse/text_search/text_search.py`                                                                                    | `methods/text-search.rst`, `dev/reference.rst`                                 |
  | `src/alphauniverse/text_search/artifacts/{text_views,text_projector,text_index}.py`                                                  | `dev/reference.rst`, `glossary.rst`                                            |
  | `src/alphauniverse/source.py`, `scripts/alphauniverse_cosmos.py`                                                         | `index.rst`                                                                    |
  | `modal_app.py`                                                                                                                    | `dev/reference.rst`, `dev/how-to.rst`                                          |
  | `tests/**`, `.github/workflows/**`                                                                                                | `dev/reference.rst`, `dev/how-to.rst`                                          |

- A term a page introduces gets a `glossary.rst` entry, and the page links it with `:term:`.
- A schematic whose subject changes is redrawn in the same pull request.
