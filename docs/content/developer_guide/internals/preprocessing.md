# Preprocessing

Start at [Preprocessor](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/preprocessing/preprocessor.py).
`fit_transform` runs `_fit_algorithm` once and returns the transformed data.
`transform` reuses the fitted state, including training statistics, for new
samples. Keep the explicit fit sequence in sync with `transformer_types()`,
which also determines the order for transformation and serialization.

## Follow a feature through the pipeline

1. For each input object, `Scaler` applies the configured centering,
   standardization, latitude weighting and user weights, in that order.
2. `DimensionRenamer` avoids collisions. `MultiIndexConverter` handles
   existing MultiIndexes before `Stacker` combines dimensions into sample
   and feature axes. A second conversion handles indexes created by stacking.
3. `Sanitizer` handles missing rows and columns per object.
   `Concatenator` joins the results along the feature axis, assigning unique
   positions and remembering the original coordinates for each block.

Inverse paths run in reverse order. Check that data and components recover
the feature layout, coordinates, masked locations and input structure
(`DataArray`, `Dataset` or list). Only reconstructed data undo scaling and
weighting. Fitted scores recover the training sample index. Projections use
`inverse_transform_scores_unseen` to restore labels from the new input.

## Trace a missing-value regression

[Sanitizer](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/preprocessing/sanitizer.py)
records coordinates and a valid-feature mask at fit. On transform it checks
feature coordinates even if `check_nans=False`.

- **Checks enabled:** Compute validity masks and counts. Entirely missing
  samples and features can be dropped. Reject partial NaNs and changes to
  the fitted feature mask. A mask with the same count but different
  locations is a useful counterexample.
- **Checks disabled:** Skip NaN validation and dropping. Use clean data to
  test the lazy path. With checks enabled, computing the masks can read
  the input even when the returned array is lazy.

Start with [the sanitizer tests](https://github.com/xarray-contrib/xeofs/blob/main/tests/preprocessing/test_sanitizer.py).
The `synthetic_dataarray` fixture in
[tests/conftest.py](https://github.com/xarray-contrib/xeofs/blob/main/tests/conftest.py)
passes `nan_policy` to the generator: try `no_nan`, `fulldim` (a masked
feature) and `isolated`, with both NumPy and Dask. Construct an all-NaN
sample separately: the sanitizer reindexes fitted scores along the sample
axis, but reindexes data and components along the feature axis.

Test entirely missing samples in unseen data separately. With checks enabled,
the sanitizer currently drops these samples without reindexing unseen scores.
With one sample dimension, the corresponding date can disappear. With stacked
sample dimensions, restoring the full index can raise `CoordinateValidationError`.

Follow the case through the [preprocessor round trips](https://github.com/xarray-contrib/xeofs/tree/main/tests/preprocessing)
and [EOF tests](https://github.com/xarray-contrib/xeofs/blob/main/tests/models/single/test_eof.py).
Project unseen samples with a matching mask, then move the mask and check
the error. Verify values and labels, and [monitor Dask tasks](../testing.md)
through fit and transform where laziness is expected.
