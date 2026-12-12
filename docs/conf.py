# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import dataclasses
from functools import partial

import pyarrow as pa
import sphinxcontrib.bibtex.plugin
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import AuthorYearReferenceStyle

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "alphaUniverse"
copyright = "2026, Hanbang Wu, Biprateep Dey, Nolan Koblischke, Joshua Speagle"
author = "Hanbang Wu, Biprateep Dey, Nolan Koblischke, Joshua Speagle"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinxcontrib.bibtex",
]
autodoc_mock_imports = ["faiss", "sklearn", "torchvision"]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable", None),
}

round_brackets = partial(BracketStyle, left="(", right=")")


@dataclasses.dataclass
class AstronomyReferenceStyle(AuthorYearReferenceStyle):
    bracket_parenthetical: BracketStyle = dataclasses.field(
        default_factory=round_brackets
    )
    bracket_textual: BracketStyle = dataclasses.field(default_factory=round_brackets)
    author_year_sep: str = " "


sphinxcontrib.bibtex.plugin.register_plugin(
    "sphinxcontrib.bibtex.style.referencing", "astronomy", AstronomyReferenceStyle
)
bibtex_bibfiles = ["references.bib"]
bibtex_reference_style = "astronomy"

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_static_path = ["_static"]
html_favicon = "_static/favicon.svg"
html_theme_options = {
    "light_logo": "alphauniverse-lockup-light.svg",
    "dark_logo": "alphauniverse-lockup-dark.svg",
    "sidebar_hide_name": True,
}


def schema_block(app, what, name, obj, options, lines):
    if isinstance(obj, pa.Schema):
        lines[:] = ["::", ""] + [f"   {line}" for line in str(obj).splitlines()]


def drop_type_docstring(app, what, name, obj, options, lines):
    if what == "data" and obj.__doc__ == type(obj).__doc__:
        lines.clear()


def setup(app):
    app.connect("autodoc-process-docstring", schema_block)
    app.connect("autodoc-process-docstring", drop_type_docstring)
