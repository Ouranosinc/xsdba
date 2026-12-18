=========
Changelog
=========

`Unreleased <https://github.com/Ouranosinc/xsdba>`_ (latest)
------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* No change.

Fixes
^^^^^
* Fixed a typo in the ``README.rst`` that broke the formatting on PyPI. (:pull:`356`).
* Removed the now-broken CLI entrypoint for `xsdba` from the package configuration. (:pull:`357`).

.. _changes_0.9.0:

`v0.9.0 <https://github.com/Ouranosinc/xsdba/tree/0.9.0>`_ (2026-12-17)
-----------------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`), Éric Dupuis (:user:`coxipi`), Pascal Bourgault (:user:`aulemahal`).

Changes
^^^^^^^
* `xsdba` no longer has the ``extras`` recipe (``xsdba[extras]``). Instead, it now offers three new recipes (all are installed when using ``xsdba[all]``). (:pull:`340`):
    * ``dotc``: For 'dOTC' functionality support.
    * ``optimization``: For optional mathematical optmimization libraries.
    * ``xclim``: For compatible version of `xclim`.
* The unused CLI entrypoint and module (`cli.py`) has been removed. Additionally, dependencies `rich` and `typer` have been made redundant and are no longer core dependencies. (:pull:`340`).
* ``xsdba.MBCn`` now works with different time sizes for ``sim``. (:issue:`303`, :pull:`313`).

Fixes
^^^^^
* When attempting to star import or call functions from modules dependent on `xclim`, `xsdba` will now raise an ``ImportError`` with a specific descriptive message. (:pull:`340`).
* ``xsdba.properties.mininimum`` has been renamed to ``xsdba.properties.minimum``. (:pull:`340`).

Internal changes
^^^^^^^^^^^^^^^^
* The testing suite can now be run without `xclim`. Affected tests are now guarded with ``pytest.importorskip("xclim")`` and ``pytest.mark.requires_xclim``. (:pull:`340`).
* ``tox.toml`` has been adjusted to run build tests without `xclim` by default. (:pull:`340`).
* ``xsdba.testing.utils`` has been adjusted to more closely align with safer conventions used in `xclim`. (:pull:`340`):
    * `pooch` is now only imported if a function requiring it is called.
    * Typing of functions is now more accurate.
    * A new convenience function ``open_dataset`` (for opening testing datasets) has been added for example scripts.
* Documentation adjustments:
    * The documentation on ReadTheDocs no longer installs the ``dev`` dependency group (dependencies were unused). (:pull:`340`).
    * Uniformize the use of LaTeX mathematical operators in mathematical expressions. (:pull:`343`).
* The `xclim` migration page has been updated to reflect changes made in the recent v1.0 release. (:pull:`344`).
* Pin upper bound `scipy <1.18` only for optional `sbck` support (``pip install xsdba[sbck]``). (:pull:`351`).
* ``matplotlib`` and ``filelock`` removed from the main dependencies, moved to the ``dev`` and ``io`` dependency groups necessary for testing. (:pull:`355`).

.. _changes_0.8.0:

`v0.8.0 <https://github.com/Ouranosinc/xsdba/tree/0.8.0>`_ (2026-11-16)
-----------------------------------------------------------------------

Contributors: Gabriel Rondeau-Genesse (:user:`RondeauG`), Éric Dupuis (:user:`coxipi`), Mark Morrissey (:user:`klemmeri`), Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* New property: ``xsdba.properties.thresholded_quantile``. (:pull:`304`).
* Make ``xsdba.properties`` compatible with `xclim >=1.0`. (:pull:`304`).
* New groups that generalize seasons (season starting at any possible month, or with a duration of six months) can now be given in properties and measures. (:pull:`304`).

Fixes
^^^^^
* ``xsdba.measures.circular_bias`` was fixed, the previous implementation gave the wrong sign in some cases. (:issue:`307`, :pull:`308`).
* Fix handling of cases including nan values in ``xsdba.properties.decorrelation_length`` and ``xsdba.properties.spatial_correlogram``. (:pull:`308`).
* ``xsdba.QuantileDeltaMapping`` now correctly handles the computation of ranks where there are tied values. (:issue:`326`, :pull:`329`).

Breaking changes
^^^^^^^^^^^^^^^^
* Many arguments name in ``xsdba.properties`` have been changed to reflect the nomenclature in `xclim` v1.0; This includes changes where ``op`` is either renamed as `statistic` or `condition`, depending on the context. (:pull:`304`).
* Python3.10 support has been officially dropped. (:pull:`332`).

Internal changes
^^^^^^^^^^^^^^^^
* `scipy` is pinned below 1.18 as ``scipy.stats.rankdata`` with method "max" now outputs 'float' instead of 'int'. The pin will be removed when the problem is handled upstream in SBCK. (:pull:`308`).
* New sub-module ``xsdba.calendar`` which moves code from ``xsdba.base``. (:pull:`304`).
* Ranking functions using `bottleneck` were rewritten with a custom numba function to avoid dependency on bottleneck. (:issue:`288`, :issue:`326`, :issue:`327`, :pull:`329`).
* Linting and deployment workflows now run `dist` file metadata checks using `twine`. (:pull:`309`).
* Updated the cookiecutter template to the latest version. (:pull:`332`):
    * Python CI dependencies are now found under the ``.github`` directory.
    * AI policies have been updated to be more in sync with those of other Ouranos projects.
    * Release documentation has been updated to reflect current practices.

.. _changes_0.7.0:

`v0.7.0 <https://github.com/Ouranosinc/xsdba/tree/0.7.0>`_ (2026-06-16)
-----------------------------------------------------------------------

Contributors: Gabriel Rondeau-Genesse (:user:`RondeauG`), Pascal Bourgault (:user:`aulemahal`), Éric Dupuis (:user:`coxipi`), Juliette Lavoie (:user:`juliettelavoie`), Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* Add ``max_tail_factor`` arg  to quantile mapping functions. (:pull:`279`, :issue:`278`).
* Add ``mult_skip_zeros`` to detrending classes. (:pull:`279`, :issue:`289`).
* New example in notebook `advanced_example.ipynb` showing how to use spectral utils (``xsdba.processing.spectral_filter`` and ``xsdba.properties.spectral_variance``). (:issue:`247`, :pull:`259`, :pull:`282`).
* `QuantileDeltaMapping.adjust` now allows using training grouper by setting `rank_window` to `True`. (:issue:`287`, :pull:`288`).
* ``xsdba.utils.rank`` accepts a new argument: `random_tiebreaking`. If set to `True`, equal values are now ranked with distinct ranks. (:issue:`182`, :pull:`183`).
* New `VarianceScaling` adjustment method. (:pull:`285`).

Breaking changes
^^^^^^^^^^^^^^^^
* Default values for `frac` and `power` in ``xsdba.adjustment.ExtremeValues`` have been changed to '0.7' and '3', respectively. (:pull:`262`).
* The order of the arguments has been reorganized in ``xsdba.processing.spectral_filter``.  (:pull:`259`).
* `delta` is no longer computed automatically from the `lat` or `rlat` field in ``xsdba.processing.spectral_filter``.  (:pull:`259`).

Fixes
^^^^^
* Fixed property ``return_value`` and ``decorrelation_length`` for `dask` inputs. (:issue:`266`, :pull:`267`).
* Fix `adapt_freq` processing in training when ``xsdba.Grouper`` uses `add_dims`. (:issue:`182`, :pull:`183`, :pull:`291`).

Internal changes
^^^^^^^^^^^^^^^^
* Updated the cookiecutter template to the latest version. (:pull:`276`):
    * Migrated developement-based `optional-dependencies` to `dependency-groups`.
    * Sets token-based workflows to run within an `automation` environment.
    * Updated and synchornized dependencies.
    * `pre-commit` has been replaced by `prek`.
    * `Makefile` now handles some dependency installation logic.
    * `tox.ini` has been replaced by `tox.toml` with v4.52.0 standards.
* Documentation adjustments. (:pull:`283`):
    * Added an acknowledgement statement about Ouranos to the `README.rst` and the rendered documentation.
    * Added the Ouranos logo with light/dark theme support for `furo`.
    * Added an `intersphinx` mapping for `xarray` objects.
* `xsdba` now has guidance documents on acceptable usages of AI and the expected methods of AI usage disclosure. See the documentation for more details. (:pull:`293`).
* Fast-forwarded the cookiecutter with the latest changes. (:pull:`293`):
    * Adjusted the permissions for some workflows to address security issues.
    * Added the new "standard" AI disclosure guidance for code contributions.
    * Updated the ReadTheDocs configuration to use newer OS and conda images.
    * Modified ``make servedocs`` to use `sphinx-autobuild` (``make livehtml``).
    * Added guidance for maintainers on git commit signing and immutable releases.
    * Adjusted the source distribution inclusion/exclusion list.
    * Set `bump-my-version` to sign tags by default.

.. _changes_0.6.1:

`v0.6.1 <https://github.com/Ouranosinc/xsdba/tree/0.6.1>`_ (2026-03-03)
-----------------------------------------------------------------------

Contributors: Éric Dupuis (:user:`coxipi`), Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* Development dependencies now follow the `dependency-groups` standard (`PEP 735 <https://peps.python.org/pep-0735/>`_). (:pull:`276`).

Fixes
^^^^^
* Replace deprecated `numpy.in1d` call with `numpy.isin`. (:issue:`260`, :pull:`261`).

Internal changes
^^^^^^^^^^^^^^^^
* Updated pre-commit hooks and ignored `ruff` rule ``D420`` due to a bug in its implementation. (:pull:`263`).

.. _changes_0.6.0:

`v0.6.0 <https://github.com/Ouranosinc/xsdba/tree/0.6.0>`_ (2026-02-11)
-----------------------------------------------------------------------

Contributors: Éric Dupuis (:user:`coxipi`), Trevor James Smith (:user:`Zeitsperre`), Pascal Bourgault (:user:`aulemahal`), Juliette Lavoie (:user:`juliettelavoie`).

Changes
^^^^^^^
* `numpy` >=1.26 and `numba` >=0.58.1 are now required. (:pull:`231`).
* `xsdba` now officially supports Python 3.14 and `pandas` >=3.0. (:issue:`251`, ::pull:`252`).
* ``xsdba.processing.to_additive_space`` option `clip_next_to_bounds` was changed to an optional string with modes: "strict"  and "permissive".
  The "permissive" mode allows to reduce a larger range of a variable `[lower-a, upper+b]` to a smaller range `]lower, upper[`.
  The strict mode only allows to change closed bounds `[lower, upper]` to open bounds  `]lower, upper[` (to ensure non-singular behaviour with log / logit transforms). (:pull:`194`).

Fixes
^^^^^
* ``xsdba.adjustment.ExtremeValues`` now throws an error with a clear message when the clustered precipitation exceed `1-q_thresh`.
  This happens when `cluster_thresh` is too small (still in the bulk of the distribution). (:issue:`177`, :pull:`184`).
* ``xsdba.properties.spectral_variance`` now works with a `delta` that is not `None`. (:pull:`217`).
* ``xsdba.loess.loess_smoothing`` fixed for cases when the input has many zeros. (:issue:`100`, :pull:`208`).
* Fixed an issue with attribute fields added to normalized arrays under newer `xarray` versions. (:pull:`223`).
* ``xsdba.processing.spectral_filter`` now works with a `lambda_long` and `lambda_short` that are not `None`. (:pull:`220`).
* Prepend history of operations within dataset attributes instead of appending them. (:pull:`238`).
* ``xsdba._processing._adapt_freq`` now avoids inserting nans. This was solved using `(dP0 <= 0)| (dP0.isnull())` and not `dP0 < 0` as a condition. (:pull:`239`, :issue:`248`, :pull:`249`).
* More edge cases and compatibility with `numpy <2.0` were fixed  to ensure ``xsdba.processing.to_additive_space`` does not yield singular values in the log / logit transforms in relation with the machine resolution. (:pull:`194`).
* ``xsdba.properties.decorrelation_length`` now handles all-nan slices correctly. (:issue:`255`, :pull:`256`).

Internal changes
^^^^^^^^^^^^^^^^
* Removed the ``benchmark.ipynb`` notebook from the documentation as it was specifically written for benchmarking purposes. (:issue:`167`, :pull:`206`).
* Removed the API references to ensure that the documentation favours the user guide for learning how to use `xsdba` and the module index for finding specific functions/classes. (:issue:`63`, :pull:`206`)
* Adjusted docstrings to allow `flake8` violations (``RST210`` and ``RST213``; `\*\*` and `\*` syntax) in docstrings and `pylint` exceptions for titles with underbars. (:issue:`167`, :pull:`206`)
* Updated the cookiecutter template to use the latest version of `cookiecutter-pypackage`. (:pull:`205`):
    * Added a `CITATION.cff` file for better citation metadata.
    * Replace `black`, `blackdocs` and `isort` pre-commit hooks with `ruff`.
    * Updated Contributor Covenant Agreement to v3.0.
    * Various updates to CI dependencies and configurations.
* The minimum supported `pytest` is now v9.0 and above. `pytest` conventions and configurations have been updated to use the new TOML format. (:pull:`231`).
* Many `DeprecationWarning` API changes from dependencies have been addressed. (:pull:`250`):
    * Replaced `xarray.cftime_range` with `xarray.date_range(..., use_cftime=True)`.
    * Import check for `numpy.trapezoid` (replacement of `numpy.trapz`).
    * Refactored `grouped_time_indexes` to use `GroupBy.map` instead of `GroupBy.apply`.

.. _changes_0.5.0:

`v0.5.0 <https://github.com/Ouranosinc/xsdba/tree/0.5.0>`_ (2025-07-21)
-----------------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`), Éric Dupuis (:user:`coxipi`), Juliette Lavoie (:user:`juliettelavoie`), Pascal Bourgault (:user:`aulemahal`).

Changes
^^^^^^^
* Make additional grouping dimensions optional for methods accepting the ``group`` argument, except ``Loci`` and ``PrincipalComponents``. (:issue:`99`, :issue:`144`, :pull:`151`).
* Speed up import by activating `cache=True` for in numba-accelerated functions from ``xsdba.nbutils``. (:pull:`135`).
* Added a new installation recipe (``pip install xsdba[sbck]``) for installing the `SBCK` package. (:pull:`139`):
    * Note that `SBCK` support is experimental and that the `pybind11` library must be installed prior to installing `SBCK`.
* New functions related to spectral properties in Fourier space:
    * Perform a spectral filter with ``xsdba.processing.spectral_filter`` with a low-pass filter with a cosine-squared profile by default. (:pull:`88`).
    * New spatial diagnostic to compute the spectral variance of a given field ``xsdba.properties.spectral_variance``. (:pull:`88`).
* ``xsdba.units.convert_units_to`` now wraps a private function ``_convert_units_to``. (:pull:`145`).
* ``xsdba.jitter_over_thresh`` is available directly in training methods by passing the `jitter_over_thresh_value` and `jitter_over_thresh_upper_bnd`  arguments. (:pull:`110`).
* Throw an error if `group=Grouper('5D',window)` is used with a biasadjust method other than `MBCn`.
* ``xsdba.processing.to_additive_space`` accepts `clip_next_to_bounds`, which avoids infinities by ensuring `lower_bound < data < upper_bound`. (:issue:`164`, :pull:`165`).
* Allow nan values in ``xsdba.measures.rmse`` and ``xsdba.measures.mae``. (:pull:`170`).
* The adaptation of frequencies through `adapt_freq_thresh_value` is now applied in the adjusting step as well. (:pull:`160`).
* ``xsdba.adjustment.ExtremeValues`` now accepts a DataArray for `cluster_thresh`, letting specify distinct thresholds for multiple locations. (:issue:`177`, :pull:`179`).
* Updated minimum supported versions of `SBCK` (v1.4.2) and `numpy` (v1.25). (:pull:`180`).

Fixes
^^^^^
* Fix ``xsdba.base.get_coordinates`` to avoid using a private xarray function.(:pull:`147`, :issue:`148`).
* Fix ``xsdba.processing.from_additive_space`` to handles units correctly by using `convert_units_to` instead of `harmonize_units`. (:pull:`146`).
* Fix the order of `clip_next_to_bounds` in ``xsdba.processing.to_additive_space``. (:pull:`169`).

Internal changes
^^^^^^^^^^^^^^^^
* The `tox` and CI configurations now support the installation of `SBCK` and `Eigen3` for testing purposes. (:pull:`139`).
* The `coveralls` tox keyword has been renamed to `coverage` to avoid confusion with the `coveralls` service. (:pull:`139`).
* The order of arguments in the following private functions was changed: ``xsdba._adjustment.{_fit_on_cluster,_fit_cluster_and_cdf, _extremes_train_1d}``.
* Updated the package metadata to reflect development progress and list user :user:`aulemahal` as a primary developer (:pull:`180`).

.. _changes_0.4.0:

`v0.4.0 <https://github.com/Ouranosinc/xsdba/tree/0.4.0>`_ (2025-04-03)
-----------------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`), Jan Haacker (:user:`j-haacker`), Éric Dupuis (:user:`coxipi`).

Changes
^^^^^^^
* `xsdba` now supports Python3.13. Metadata and CI have been adjusted. (:pull:`105`).
* Unpinned `numpy` and raised minimum supported versions of a few scientific libraries. (:pull:`105`).
* More code that needed to be ported from `xclim` has been added. This includes mainly documentation, as well as testing utilities and a benchmark notebook. (:pull:`107`).

Fixes
^^^^^
* For `fastnanquantile`, `POT`, and `xclim` have been added to a new `extras` install recipe. All dependencies can be installed using the ``$ python -m pip install xsdba[all]`` command. Documentation has been added. (:pull:`105`).
* Several small `dask`-related issues (chunking behaviour, dimension order when broadcasting variables, lazy array preservation) have been fixed. (:issue:`112`, :issue:`113`, :pull:`114`).
* ``xsdba.processing.escore`` now correctly handles all-nan slices. (:issue:`109`, :pull:`108`).
* `xsdba` now uses directly `operator` instead of using `xarray`'s derived `get_op` function. A refactoring in `xarray` had changed the position of `get_op` which caused a bug. (:pull:`120`).
* For more than 1000 quantiles, `fastnanquantile` is not used anymore, as it would throw an error. (:issue:`119`, :pull:`123`).
* `Grouper` now throws an error if `group='time'` is used  with `window>1`. (:issue:`104`, :pull:`122`).
* Slightly reduce "maximum" in `jitter` to fix dtype conversion issue. (:issue:`124`, :pull:`125`).

Internal changes
^^^^^^^^^^^^^^^^
* `tox` has been configured to test Python3.10 builds against `numpy >=1.24.0,<2.0` in the GitHub Workflow pipeline. Passing the `numpy` keyword to `tox` (``$ tox -e py3.10-numpy``) will adjust the build. (:pull:`105`).
* Authorship and Zenodo metadata have been updated. Order of contributions is now developers followed by contributors in alphabetical order. (:pull:`116`).
* `MBCn.adjust` now re-performs the check on `ref` and `hist` to ensure they have compatible time arrays (the check is done a second time in `adjust` since `ref` and `hist` are given again). (:pull:`118`).
* Updated `docs` dependencies to use `sphinx>=8.2.2`. (:pull:`133`).

.. _changes_0.3.2:

`v0.3.2 <https://github.com/Ouranosinc/xsdba/tree/0.3.2>`_ (2025-03-06)
-----------------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`).

Fixes
^^^^^
* Packaging and security adjustments. (:pull:`106`):
    * Added `deptry`, `codespell`, `vulture`, and `yamllint` to the dev dependencies.
    * Added a few transitive dependencies (`packaging`, `pandas`) to the core dependencies.
    * Added `fastnanquantile` to the `dev` dependencies (to be placed in an `extras` recipe for `xsdba` v0.4.0+).
    * Configured `deptry` to handle optional imports.
    * A new Makefile command `lint/security` has been added (called when running `$ make lint`).
    * Updated `tox.ini` with new linting dependencies.

.. _changes_0.3.1:

`v0.3.1 <https://github.com/Ouranosinc/xsdba/tree/0.3.1>`_ (2025-03-04)
-----------------------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* Added `POT` to the development dependencies. (:pull:`96`).

Fixes
^^^^^
* Adjusted the documentation dependencies and the `sphinx` configuration to fix the ReadTheDocs build. (:pull:`96`).

.. _changes_0.3.0:

`v0.3.0 <https://github.com/Ouranosinc/xsdba/tree/0.3.0>`_ (2025-03-04)
-----------------------------------------------------------------------

Contributors: Pascal Bourgault (:user:`aulemahal`), Éric Dupuis (:user:`coxipi`), Trevor James Smith (:user:`Zeitsperre`).

Announcements
^^^^^^^^^^^^^
* `xsdba` is now available as a package on the Anaconda `conda-forge` channel. (:pull:`82`).

Changes
^^^^^^^
* Remove the units registry declaration and instead use whatever is set as pint's application registry.
  Code still assumes it is a registry based upon the one in cf-xarray (which exports the `cf` formatter). (:issue:`44`, :pull:`57`).
* Updated the cookiecutter template to use the latest version of `cookiecutter-pypackage`. (:pull:`71`):
    * Python and GitHub Actions versions have been updated.
    * Now using advanced CodeQL configuration.
    * New pre-commit hooks for `vulture` (find dead code), `codespell` (grammatical errors), `zizmor` (workflow security), and `gitleaks` (token commit prevention).
    * Corrected some minor spelling and security issues.
* Added `upstream` testing to the CI pipeline for both daily and push events. (:pull:`61`).
* Import last changes in xclim before the embargo (:pull:`80`).
* `xsdba` has begun the process of adoption of the OpenSSF Best Practices checklist. (:pull:`82`).
* `xclim` migration guide added. (:issue:`62`, :pull:`86`).
* Add a missing `dOTC` example to documentation. (:pull:`86`).
* Add a new grouping method specific for `MBCn` which called by passing `group=Grouper("5D", window=n)` where `n` is an odd positive integer. (:pull:`79`).

Fixes
^^^^^
* Gave credits to the package to all previous contributors of ``xclim.sdba``. (:issue:`58`, :pull:`59`).
* Pin `sphinx-codeautolink` to fix ReadTheDocs and correct some docs errors. (:pull:`40`).
* Removed reliance on the `netcdf4` package for testing purposes. The `h5netcdf` engine is now used for file IO operations. (:pull:`71`).
* Changes to reflect the change of library name `xsdba`. (:pull:`72`).
* Revert changes to allow using `group="time.dayofyear"` and `interp="linear"` in adjustment methods. (:pull:`86`).

.. _changes_0.2.0:

`v0.2.0 <https://github.com/Ouranosinc/xsdba/tree/0.2.0>`_ (2025-01-09)
-----------------------------------------------------------------------

Contributors: Éric Dupuis (:user:`coxipi`), Trevor James Smith (:user:`Zeitsperre`).

Changes
^^^^^^^
* Split `sdba` from `xclim` into its own standalone package. Where needed, some common functionalities were duplicated: (:pull:`8`)
    * ``xsdba.units`` is an adaptation of the ``xclim.core.units`` modules.
    * Many functions and definitions found in ``xclim.core.calendar`` have been adapted to ``xsdba.base``.
* Dependencies have been updated to reflect the new package structure. (:pull:`45`).
* Updated documentation configuration: (:pull:`46`)
    * Significant improvements to the documentation content and layout.
    * Now using the `furo` theme for `sphinx`.
    * Notebooks are now linted and formatted with `nbstripout` and `nbqa-black`.
    * CSS configurations have been added for better rendering of the documentation and logos.
* Added the `vulture` linter (for identifying dead code) to the pre-commit configuration. (:pull:`46`).

.. _changes_0.1.0:

`v0.1.0 <https://github.com/Ouranosinc/xsdba/tree/0.1.0>`_
----------------------------------------------------------

Contributors: Trevor James Smith (:user:`Zeitsperre`)

Changes
^^^^^^^
* First release on PyPI.
