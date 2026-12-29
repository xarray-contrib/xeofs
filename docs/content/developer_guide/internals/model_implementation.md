# Implement a model

For a method that analyzes one set of features, subclass
[BaseModelSingleSet](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/single/base_model_single_set.py).
Its public methods handle [preprocessing](preprocessing.md) and restore
labels. `_fit_algorithm` and `_transform_algorithm` receive a 2D `DataArray`
with dimensions named by `self.sample_name` and `self.feature_name`.

For two sets, see [BaseModelCrossSet](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/cross/base_model_cross_set.py).
It preprocesses each set separately and also requires `_predict_algorithm`,
`_get_components` and `_get_scores`. Check its signatures before adapting
the single-set example.

## Implement the three required single-set hooks

This minimal version of {py:class}`xeofs.single.EOF` illustrates the contract.
The [full implementation](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/single/eof.py)
also computes variance diagnostics.

```python
import xarray as xr

from xeofs.linalg.decomposer import Decomposer
from xeofs.single.base_model_single_set import BaseModelSingleSet


class MyModel(BaseModelSingleSet):
    def _fit_algorithm(self, data):
        svd = Decomposer(**self._decomposer_kwargs)
        svd.fit(data, dims=(self.sample_name, self.feature_name))
        self.data.add(svd.V_, "components")
        self.data.add(svd.U_ * svd.s_, "scores")
        self.data.add(svd.s_, "norms")
        self.attrs["model"] = "MyModel"
        self.data.set_attrs(self.attrs.copy())
        return self

    def _transform_algorithm(self, data):
        scores = xr.dot(data, self.data["components"], dim=self.feature_name)
        return scores.rename("scores")

    def _inverse_transform_algorithm(self, scores):
        components = self.data["components"].sel(mode=scores.mode)
        return xr.dot(components.conj(), scores, dim="mode")
```

- **Fit:** Pass the solver and computation settings to the decomposer.
  The inherited accessors expect `components` (feature, mode), `scores`
  (sample, mode) and `norms` (mode). EOF stores unit components, scores
  scaled by singular values, and those singular values as norms.
- **Transform:** Return unnormalized projections. The base class handles
  `normalized=True`. See [Preprocessing](preprocessing.md) for missing
  samples in unseen data.
- **Inverse transform:** `_inverse_transform_algorithm` receives scores
  with public sample dimensions such as `(mode, year, time)`. Contract
  only `mode` to preserve those dimensions. Select the supplied modes
  because callers may request a subset. The base class handles normalized
  inputs and restores the data layout and scale.

## Check the result

With both modes retained, the model should reconstruct the input, including
the mean removed during fitting:

```python
data = xr.DataArray(
    [[1.0, 2.0], [3.0, 1.0], [2.0, 6.0]],
    dims=("time", "site"),
    coords={"time": [0, 1, 2], "site": ["a", "b"]},
)
model = MyModel(n_modes=2, solver="full").fit(data, dim="time")
xr.testing.assert_allclose(model.transform(data), model.scores())
xr.testing.assert_allclose(model.inverse_transform(model.scores()), data)
```

For additional accessors, use the preprocessor's `inverse_transform_data`,
`inverse_transform_components` or `inverse_transform_scores` according to
the axes present. Mode-only quantities such as `self.data["norms"]` need
no inverse transformation.

## Integrate a model into xeofs

1. Follow [Making changes](../making_changes.md). For new constructor
   options, retain parameters in `_params` for reconstruction on load.
   Check serialization of any extra fitted state.
2. Export a single-set class in [`xeofs/single/__init__.py`](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/single/__init__.py),
   including `__all__`. Document the interface and add the public name to
   the [autosummary list](https://github.com/xarray-contrib/xeofs/blob/main/docs/content/api_reference/single_set_analysis.rst).
   Build and check the {ref}`api_reference` entry.
3. Use [the EOF tests](https://github.com/xarray-contrib/xeofs/blob/main/tests/models/single/test_eof.py)
   for projections, reconstruction, normalization and save/load cases.
   Add [independent numerical and laziness checks](../testing.md) for your
   method, including relevant approximations and custom dimension names.
