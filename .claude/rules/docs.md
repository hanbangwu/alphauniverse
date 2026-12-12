---
paths:
  - "docs/**"
  - "README.md"
  - "CLAUDE.md"
  - ".claude/rules/**"
---

# Docs

- `docs/` is a Sphinx project in reStructuredText, published on Read the Docs from `.readthedocs.yaml`. It is organized by feature, not by audience, in the toctrees of `docs/index.rst`:
  - Getting started (`docs/getting-started.rst`): install, the data environment variables and a first search.
  - User guide (`docs/guide/`): one page per feature for astronomers who code. Each page explains the method first, with machine-learning terms explained and math in place of prose where it is shorter, then ends with a "Using it" section of short examples calling the public API.
  - Reference: the API (`docs/api.rst`), rendered from docstrings, the glossary and the bibliography.
  - Development (`docs/dev/`): for developers who know astronomy; explain neither astronomy nor standard tooling.
- Each fact has one home:
  - `README.md`: what the library does with one example, what is built on it, and a link to the docs.
  - `docs/index.rst`: what the library is, what is built on it, and the dataset.
  - `docs/getting-started.rst`: installing the library, its data and one first search.
  - `docs/guide/concepts.rst`: what AION does with a galaxy: tokens, embeddings, predictions.
  - `docs/guide/`: how each feature works and how to call it, one page each.
  - `docs/api.rst`: the public API, rendered from docstrings.
  - `docs/glossary.rst`: one-line definitions of the terms the pages use, linked with `:term:`.
  - `docs/figures/`: schematics as SVG, drawn in `currentColor` and included with `.. raw:: html` so they follow the light and dark themes.
  - `docs/dev/commands.rst`: the commands.
  - `docs/dev/internals.rst`: the build, which code runs each feature, the artifacts, and the tests and CI.
  - `docs/references.bib`: every paper the docs cite, cited with `:cite:p:` or `:cite:t:`, its title in double braces to keep its case; `docs/references.rst` lists them.
- The docs build with warnings as errors, locally (`uv run --group docs make -C docs html`), in CI and on Read the Docs. Their dependencies live in the `docs` dependency group, not the `build` extra.
