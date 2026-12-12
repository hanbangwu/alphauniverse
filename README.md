# alphaUniverse

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/alphauniverse-header-dark.svg" />
  <img src="docs/_static/alphauniverse-header-light.svg" alt="alphaUniverse: the embedding-based virtual astronomical observatory" />
</picture>

`alphauniverse` is a Python library for searching galaxies of the [COSMOS](https://en.wikipedia.org/wiki/COSMOS_field) field through [AION](https://arxiv.org/abs/2510.17960), [Polymathic](https://polymathic-ai.org/)'s foundation model for astronomy.

- **Slot-level and whole-mode search**: pick image regions, wavelengths and catalog values of a galaxy in any of its surveys, or whole surveys, and rank every galaxy by predictive query likelihood over AION's predictions.
- **Text search**: search galaxies in natural language.
- **Predictions**: read what AION expects a galaxy's image, spectrum and catalog values to be, including in surveys that never observed it.

```python
import alphauniverse

text_search_results = alphauniverse.search_by_text("a spiral galaxy with a bright bar")
```

See the [documentation](https://alphauniverse.readthedocs.io) for installing it, the data it reads, and how each feature works.

## Web

The [**website**](https://alphauniverse.aiforscientists.org), built on the library in [`alphauniverse-web`](https://github.com/hanbangwu/alphauniverse-web), is a GUI for alphaUniverse with a [Legacy Survey](https://www.legacysurvey.org/viewer)-style sky view, parametric UMAP of AION embeddings, and data exports.
