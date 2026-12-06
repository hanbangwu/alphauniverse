Benchmarks
==========

Each benchmark runs against the production artifacts, on the machine it starts on or on Modal, and writes ``docs/benchmarks/<script>.json``. Each section below is drawn from one committed report when the docs build, and names its commit and date; figures compare only within one run. :doc:`how-to` runs them.

Similarity search
-----------------

Quality
~~~~~~~

Does similarity search find galaxies that are physically alike? ``search_quality`` samples galaxies with a spectrum and a redshift, searches from each with four kinds of selection (16 consecutive spectrum tokens, every observed spectrum token, four Legacy Survey catalog values, four HSC catalog values) and reports, as a mean over queries with a 95% bootstrap interval:

- **redshift**: the median :math:`|\Delta z| / (1 + z)` between the query and its top 10 matches; lower is better. Its redshift is DESI's, else SDSS's, without the flag or limit AION's input uses.
- **identity**: the fraction of queries whose own galaxy, with its spectra and redshift hidden and predicted again, ranks in the top 10; higher is better.
- **availability** and **evidence**: each sampled galaxy is shown either with its spectrum or with it hidden, at random; these are how much more often a galaxy shown with its spectrum lands in the top 32 than its share, for galaxies more than 0.01 in :math:`|\Delta z| / (1 + z)` from the query (availability) and within it (evidence). Availability near 0 means having a spectrum alone does not lift a galaxy; positive evidence means a spectrum helps real matches.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import search_quality

   show(search_quality())

Speed
~~~~~

``search_performance`` times the checked-out commit and, when its code differs, the stored report's fastest version, alternating them so neither always runs first. Every figure is from one process: the median time of each stage of a search, whole searches with 4 image cells at 32, 64 and 128 matches, and an any-position search over 4 image cells.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import search_performance

   show(search_performance())

Query maps
----------

Speed
~~~~~

``query_map_performance`` times, on 4 galaxies, building a galaxy's agreement matrix and the All query map from it, and, over sampled queries of 4 image cells, an any-position All query map, first and repeated.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import query_map_performance

   show(query_map_performance())

Whole-mode search
-----------------

Token embeddings
~~~~~~~~~~~~~~~~

How much of a full-object search do the :term:`token embeddings <token embedding>` keep? ``token_embedding_quality`` ranks every galaxy against every other galaxy as a query, once from each mode's :term:`Gram matrix` and once from its stored vectors cut to their first :math:`k` components, and reports the share of the exact top 10 and top 100 that the vectors find. It does this for each matrix and for two full-object scores, each mode standardized per query as search combines modes: the seven same-place matrices, and the four any-position matrices with the catalog values and redshift.

Beside it are the same shares for positive-only :term:`classical MDS` of each matrix's double-centered symmetric part, which keeps the components with positive eigenvalues and ranks by :math:`-\tfrac12 \lVert E_q - E_g \rVert^2 + \tfrac12 K(g, g)`, with :math:`E_g` galaxy :math:`g`'s coordinates; the share of that part's spectrum, :math:`\sum |\lambda|`, in negative eigenvalues, which no Euclidean embedding holds; the share of the squared singular values in the first :math:`k`; and, at any position, the share of the matrix's variance about its mean in its antisymmetric part, with the share of the exact top 10 that its symmetric part finds.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import token_embedding_quality

   show(token_embedding_quality())

Retrieval from partial data
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Does a galaxy seen with less of its data still find itself? ``retrieval_quality`` encodes sampled galaxies again from part of their data, predicts every mode from that encoding, and ranks every galaxy, with all of its data, against it: by the encoding's row of each :term:`Gram matrix`, exactly and through the stored :term:`token embeddings <token embedding>` cut to their first :math:`k` components, and by the :term:`cosine similarity` of :term:`mean embeddings <mean embedding>`. Each set holds up to 512 galaxies and keeps:

- all of a galaxy's data;
- the Legacy Survey image and values alone, or HSC's alone, of a galaxy with both;
- the DESI spectrum alone, or SDSS's alone, of a galaxy with both;
- everything but the DESI spectrum and the redshift, of a galaxy with a DESI spectrum.

For each mode and for the two full-object scores of ``token_embedding_quality``, it reports the share of galaxies that rank themselves first (R@1) and in their top 10 (R@10), and their median rank, a galaxy tied with others taking their mean rank. A Gram matrix's row need not peak at its own galaxy, so the set with all the data is each score's ceiling. It also ranks the other way, as a search from the galaxy with all its data would: the encoding takes its galaxy's place among the stored galaxies and is ranked by the galaxy's own row. This uses the exact rows only, since an encoding has no stored gallery vector.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import retrieval_quality

   show(retrieval_quality())

Speed
~~~~~

``mode_search_performance`` times loading the 256-component copies of the token embeddings, then searches over all seven modes at 32 matches, at the same place and at any position: the ranking, the maps, the missing-data marks and the whole search.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import mode_search_performance

   show(mode_search_performance())

Predictions
-----------

AION predictions
~~~~~~~~~~~~~~~~

How closely does AION's predicted observation match a galaxy's own data? ``aion_prediction_quality`` compares every galaxy's :term:`AION prediction` in each mode it was observed in with its data by the reduced :math:`\chi^2`: images over the central 96 × 96 px with each pixel's inverse variance; spectra on their own wavelength grid with a free amplitude; catalog values and redshift with the dataset's errors where it has them (HSC magnitudes, redshift) and otherwise the population's robust scatter, 1.4826 times the median absolute deviation. A galaxy with nothing to compare in a mode, no valid pixel in the crop, fewer than two in a spectrum or no catalog value with an error, is left out. Beside the AION prediction it scores two references: the floor, the codec's decoding of the galaxy's own tokens, and the null, the mean AION prediction over all galaxies. *Recovered* is :math:`(\chi^2_\text{null} - \chi^2_\text{AION prediction}) / (\chi^2_\text{null} - \chi^2_\text{floor})`: 1 when the AION prediction fits as well as the galaxy's own tokens, 0 when it fits no better than the mean AION prediction. The normalized residuals :math:`(x - \mu)\sqrt{w}` are averaged by radius for images and by rest wavelength for spectra with a usable redshift. Spectra are also split into quartiles of their median S/N per pixel, :math:`x\sqrt{w}` over the valid pixels: a faint spectrum leaves the null little room above the floor, so its recovered share is small whatever the AION prediction.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import aion_prediction_quality

   show(aion_prediction_quality())

Prediction storage
~~~~~~~~~~~~~~~~~~

How much does compressing AION's predictions change search results? ``compression_quality`` predicts a sample of galaxies exactly, stores them as the library does (:doc:`reference` describes the current format), and scores the same queries of several sizes on both. For each mode and selection size it reports the stored bytes per galaxy and, over queries, the median and 5th-percentile Spearman correlation with the exact ranking, the median overlap of the top 10, and the identity and redshift checks of ``search_quality`` under both. The figures show the format stored at the report's commit.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import compression_quality

   show(compression_quality())

Text search
-----------

Quality
~~~~~~~

Does a description rank galaxies by the property it names? ``text_search_quality`` scores every galaxy against six phrasings of each side of five properties: color (:math:`g - r`), size (``SHAPE_R``), brightness (:math:`r` magnitude), shape (axis ratio :math:`(1 - e) / (1 + e)` from ``SHAPE_E1`` and ``SHAPE_E2``), all from the Legacy Survey catalog, and redshift (DESI's, else SDSS's). Over the galaxies with the property measured, each side's target is the third of galaxies at that end. For each phrasing it reports the average precision of its ranking for its target, the same for its opposite phrasing (higher means the ranking follows the phrasing, not galaxies in general), and the share of its top matches in the target. The base rate is the target's share; the random null is the 95th percentile of the average precision of 200 random unit directions.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import text_search_quality

   show(text_search_quality())

Speed
~~~~~

``text_search_performance`` times loading WeMM-Embedding and the text vectors once, then, over sampled generic queries, embedding a query, ranking every galaxy by an embedded query, and a whole ``search_by_text`` call, leaving out each one's first call.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import text_search_performance

   show(text_search_performance())
