# Making changes

For a first checkout, follow [Contributing](../contributing.md). Run commands
from the repository root. [Pixi tasks and environments](https://github.com/xarray-contrib/xeofs/blob/main/pyproject.toml)
define the available checks.

## Before editing

1. Identify the public behavior that should change and what should stay the 
   same: defaults, dimensions, coordinates, normalization, numerical results 
   within justified tolerances and saved-model compatibility.
2. For a nontrivial fix, trace shared paths and downstream callers. Pick a
   working case the fix could break. Reproduce the failure before changing the
   code when feasible; use [Testing](testing.md) to choose a regression test.
3. Handle routine implementation decisions locally. Consult a maintainer
   before making an unapproved public API or default change, changing the
   mathematics or normalization, introducing a cross-model abstraction or
   runtime dependency, or losing functionality or compatibility.

## Keep the change focused

Follow the [architecture](architecture.md) and existing interfaces where
their semantics apply. Flag existing deviations separately and discuss them
before repeating them. Simplify nearby code when it helps this task. Extract
shared code for a common concept or a demonstrated maintenance problem.

Reuse library implementations that meet the accuracy, dtype, performance
and laziness requirements. Weigh new dependencies against installation,
compatibility and upkeep costs; keep specialized ones optional where practical.
After a dependency change, run `pixi lock` and include both `pyproject.toml`
and `pixi.lock`. Use `pixi update` for deliberate updates of resolved versions.

## Update documentation

Update public docstrings and user-facing guidance when behavior changes.
Prefer [MyST Markdown](https://myst-parser.readthedocs.io/en/latest/syntax/roles-and-directives.html)
for new prose. Follow the surrounding format for small edits; migrate prose
when substantially revising it. Link pages with `[Testing](testing.md)` and
API objects with `` {py:class}`xeofs.single.EOF` ``.

Keep NumPy-style docstrings, reStructuredText API lists and templates, and
Sphinx-Gallery example formats. Edit gallery sources in `user_guide/examples/`
and API lists in `api_reference/` under `docs/content/`. The build can rewrite
tracked `auto_examples/` and `_autosummary/` files. Inspect generated diffs
and keep unrelated changes out of the patch.

## Before finishing

- Run [affected tests](testing.md), including the working case identified
  above. Try a counterexample. Run the full local suite for shared code.
- For Python changes, run `pixi run -e lint lint` and `pixi run -e lint format-check`.
  For packaging changes, run `pixi run build`.
- For documentation or API changes, run `pixi run --locked -e docs docs`
  on Linux or macOS (the environment includes R, rpy2 and Pandoc). Gallery
  examples can download data and install R packages. Check warnings,
  navigation, links and affected pages in `docs/_build/html/`.
- Review the complete diff against the target branch, including new files.
  Check scope, tests and public documentation. Report what passed, what
  remains unverified and any decisions for maintainers. See
  [Pull requests](pull_requests.md) for the evidence reviewers need.
