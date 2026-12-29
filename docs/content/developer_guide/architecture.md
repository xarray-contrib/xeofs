# Architecture

Prioritize scientific correctness, then performance, then maintainability.
A sound approximation can serve all three: randomized SVD lets a model
estimate leading modes without computing a full decomposition. Preserve that
option when refactoring and check the accuracy the method needs.

## From labeled inputs to a model and back

1. `fit(..., dim=...)` specifies the sample dimension(s). All remaining 
   dimensions are treated as feature dimensions, along which dimensionality 
   reduction is performed. Internally, the data are represented as a 
   2-dimensional matrix of shape (n_samples, n_features). For example, given 
   a field with dimensions `(time, lat, lon)` and `dim="time"`, each row 
   represents a time step and each column a spatial location.
2. [Preprocessing](internals/preprocessing.md) handles scaling, weighting,
   stacking and missing values. It produces one 2D `(sample, feature)`
   `DataArray` per set. The roles define the model boundary; their names
   are configurable. Methods must work on this representation.
3. [Model algorithms](internals/model_implementation.md) fit in this space.
   Numerical kernels may use unlabeled arrays. Keep the labels needed to put
   results back together. The model stores fitted results in a `DataContainer`
   and retains the fitted preprocessor for new data and reconstruction.
4. Public methods restore the relevant dimensions, coordinates and meaningful
   metadata. Components carry feature labels; scores carry sample labels.
   Reconstruction also undoes scaling and weighting. Restoring the original
   layout does not recover information discarded by truncating modes.

## Dask and memory

**Design goal:** For new functionality, keep Dask inputs lazy through to the
output unless the caller requests computation. Prefer one xarray path for
NumPy and Dask. Specialize when a backend requires it or the performance or
scalability benefit is substantial.

Aim to support hundreds of GB, well beyond available memory. The upper limit
is unverified. Inspecting known shapes, dtypes and chunks is cheap;
computing one Boolean can read every chunk. Account for copies, repeated
passes, rechunking and peak memory. A feature-by-feature covariance matrix
can dwarf the input when features outnumber samples.

**Current behavior:** {py:class}`xeofs.single.EOF` defaults to `compute=True`
and `check_nans=True`. Even with `compute=False`, NaN checks can execute
tasks. Disabling checks requires clean inputs. Preserve these defaults;
see [Dask support](../user_guide/core_functionalities/dask_support.rst) for
current controls and rotator limitations.
