# Testing

**Which plausible incorrect implementation would this test reject?** For
example, a transform could return the right shape with the training dates
attached to new samples. Use distinct dates and assert the resulting
coordinates as well as the projected values.

## Choose cases

- For a fix, confirm the assertion fails for the intended reason before the
  fix and passes afterwards when feasible. For a feature, test the public
  result and relevant failure cases.
- Derive expectations independently. Copying the algorithm into the test,
  mocking the behavior under test or asserting private call sequences can
  hide errors. Try a counterexample after the change: would swapping two
  features with the same shape go undetected?
- Follow shared code through its callers. Use the contracts and fixtures in
  [preprocessing](internals/preprocessing.md) and
  [model implementation](internals/model_implementation.md) to cover
  neighboring behavior with existing or new tests.

## Numerical results

For a new model, check mathematical properties and compare against an
independent reference on small data. For example, verify full-rank EOF
reconstruction and compare singular values with a direct SVD of a known
centered matrix. A round trip alone can hide matching errors in both directions.

Account for sign or complex phase ambiguity. For repeated singular values,
compare the subspace spanned by the whole group, for example via its
orthogonal projector. Justify tolerances and any changes to them using
dtype, conditioning and expected approximation error. Use fixed seeds to make
a randomized failure reproducible.

## Lazy execution

Check for tasks during the **whole operation** expected to stay lazy, including
validation and intermediate reductions. A Dask-backed result can hide eager
work. With a local scheduler, record tasks using `dask.callbacks.Callback`
as in [the decomposition tests](https://github.com/xarray-contrib/xeofs/blob/main/tests/linalg/test_decomposer.py).
Assert that no tasks ran and the result remains Dask-backed. Then compute
outside the callback and compare with the reference. Vary chunk layouts
where they affect the operation. Account for the model's
[current computation controls](architecture.md).

## Run locally

Start with the affected tests, then expand to callers and the full local
suite for shared infrastructure. For example:

```bash
pixi run test tests/preprocessing/test_sanitizer.py
pixi run test tests/models/single/test_eof.py -k transform
pixi run test
pixi run test-readme
```

Use `pixi run -e minimal-py311 test` to test without the `complete` extras.
The [CI matrix](https://github.com/xarray-contrib/xeofs/blob/main/.github/workflows/ci.yml)
lists the other locked Python environments and runs README doctests with
complete dependencies.

To reproduce the lowest-dependency checks, run the relevant pair below.
Pixi manages Python and uv in `lowest`; uv resolves PyPI dependencies
afresh with `lowest-direct`. Start the minimal check in a fresh `lowest`
environment to avoid retaining optional packages from a complete install.

```bash
pixi run -e lowest install-lowest '.[dev]'
pixi run -e lowest coverage

pixi run -e lowest install-lowest '.[dev,complete]'
pixi run -e lowest coverage --doctest-glob=README.md
```
