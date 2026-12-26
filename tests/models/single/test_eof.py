import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xeofs.single import EOF, ComplexEOF, HilbertEOF

from ...utilities import skip_if_missing_engine


def test_init():
    """Tests the initialization of the EOF class"""
    eof = EOF(n_modes=5, standardize=True, use_coslat=True)

    # Assert preprocessor has been initialized
    assert hasattr(eof, "_params")
    assert hasattr(eof, "preprocessor")


@pytest.mark.parametrize("model_type", [EOF, ComplexEOF, HilbertEOF])
@pytest.mark.parametrize("kwargs", [{}, {"solver_kwargs": None}])
def test_default_solver_kwargs_are_not_shared(model_type, kwargs):
    first = model_type(n_modes=2, **kwargs)
    second = model_type(n_modes=2, **kwargs)

    first.get_params()["solver_kwargs"]["full_matrices"] = False

    assert second.get_params()["solver_kwargs"] == {}


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_fit(dim, mock_data_array):
    """Tests the fit method of the EOF class"""

    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Assert the required attributes have been set
    assert hasattr(eof, "preprocessor")
    assert hasattr(eof, "data")


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_singular_values(dim, mock_data_array):
    """Tests the singular_values method of the EOF class"""

    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Test singular_values method
    singular_values = eof.singular_values()
    assert isinstance(singular_values, xr.DataArray)


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_explained_variance(dim, mock_data_array):
    """Tests the explained_variance method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Test explained_variance method
    explained_variance = eof.explained_variance()
    assert isinstance(explained_variance, xr.DataArray)
    # Explained variance must be positive
    assert (explained_variance > 0).all()


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_explained_variance_ratio(dim, mock_data_array):
    """Tests the explained_variance_ratio method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Test explained_variance_ratio method
    explained_variance_ratio = eof.explained_variance_ratio()
    assert isinstance(explained_variance_ratio, xr.DataArray)
    # Explained variance ratio must be positive
    assert (explained_variance_ratio > 0).all(), (
        "The explained variance ratio must be positive"
    )
    # The sum of the explained variance ratio must be <= 1
    assert explained_variance_ratio.sum() <= 1 + 1e-5, (
        "The sum of the explained variance ratio must be <= 1"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_isolated_nans(dim, mock_data_array_isolated_nans):
    """Tests the components method of the EOF class"""
    eof = EOF()
    with pytest.raises(ValueError):
        eof.fit(mock_data_array_isolated_nans, dim)


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_components(dim, mock_data_array):
    """Tests the components method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Test components method
    components = eof.components()
    feature_dims = tuple(set(mock_data_array.dims) - set(dim))
    assert isinstance(components, xr.DataArray), "Components is not a DataArray"
    assert set(components.dims) == set(("mode",) + feature_dims), (
        "Components does not have the right feature dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_components_fulldim_nans(dim, mock_data_array_full_dimensional_nans):
    """Tests the components method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_full_dimensional_nans, dim)

    # Test components method
    components = eof.components()
    feature_dims = tuple(set(mock_data_array_full_dimensional_nans.dims) - set(dim))
    assert isinstance(components, xr.DataArray), "Components is not a DataArray"
    assert set(components.dims) == set(("mode",) + feature_dims), (
        "Components does not have the right feature dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_components_boundary_nans(dim, mock_data_array_boundary_nans):
    """Tests the components method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_boundary_nans, dim)

    # Test components method
    components = eof.components()
    feature_dims = tuple(set(mock_data_array_boundary_nans.dims) - set(dim))
    assert isinstance(components, xr.DataArray), "Components is not a DataArray"
    assert set(components.dims) == set(("mode",) + feature_dims), (
        "Components does not have the right feature dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_components_dataset(dim, mock_dataset):
    """Tests the components method of the EOF class"""
    eof = EOF()
    eof.fit(mock_dataset, dim)

    # Test components method
    components = eof.components()
    feature_dims = tuple(set(mock_dataset.dims) - set(dim))
    assert isinstance(components, xr.Dataset), "Components is not a Dataset"
    assert set(components.data_vars) == set(mock_dataset.data_vars), (
        "Components does not have the same data variables as the input Dataset"
    )
    assert set(components.dims) == set(("mode",) + feature_dims), (
        "Components does not have the right feature dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_components_dataarray_list(dim, mock_data_array_list):
    """Tests the components method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_list, dim)

    # Test components method
    components = eof.components()
    feature_dims = [tuple(set(data.dims) - set(dim)) for data in mock_data_array_list]
    assert isinstance(components, list), "Components is not a list"
    assert len(components) == len(mock_data_array_list), (
        "Components does not have the same length as the input list"
    )
    assert isinstance(components[0], xr.DataArray), (
        "Components is not a list of DataArrays"
    )
    for comp, feat_dims in zip(components, feature_dims):
        assert set(comp.dims) == set(("mode",) + feat_dims), (
            "Components does not have the right feature dimensions"
        )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_scores(dim, mock_data_array):
    """Tests the scores method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array, dim)

    # Test scores method
    scores = eof.scores()
    assert isinstance(scores, xr.DataArray), "Scores is not a DataArray"
    assert set(scores.dims) == set(dim + ("mode",)), (
        "Scores does not have the right dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_scores_fulldim_nans(dim, mock_data_array_full_dimensional_nans):
    """Tests the scores method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_full_dimensional_nans, dim)

    # Test scores method
    scores = eof.scores()
    assert isinstance(scores, xr.DataArray), "Scores is not a DataArray"
    assert set(scores.dims) == set(dim + ("mode",)), (
        "Scores does not have the right dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_scores_boundary_nans(dim, mock_data_array_boundary_nans):
    """Tests the scores method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_boundary_nans, dim)

    # Test scores method
    scores = eof.scores()
    assert isinstance(scores, xr.DataArray), "Scores is not a DataArray"
    assert set(scores.dims) == set(dim + ("mode",)), (
        "Scores does not have the right dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_scores_dataset(dim, mock_dataset):
    """Tests the scores method of the EOF class"""
    eof = EOF()
    eof.fit(mock_dataset, dim)

    # Test scores method
    scores = eof.scores()
    assert isinstance(scores, xr.DataArray)
    assert set(scores.dims) == set(dim + ("mode",)), (
        "Scores does not have the right dimensions"
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_scores_dataarray_list(dim, mock_data_array_list):
    """Tests the scores method of the EOF class"""
    eof = EOF()
    eof.fit(mock_data_array_list, dim)

    # Test scores method
    scores = eof.scores()
    assert isinstance(scores, xr.DataArray)
    assert set(scores.dims) == set(dim + ("mode",)), (
        "Scores does not have the right dimensions"
    )


def test_get_params():
    """Tests the get_params method of the EOF class"""
    eof = EOF(n_modes=5, standardize=True, use_coslat=True)

    # Test get_params method
    params = eof.get_params()
    assert isinstance(params, dict)
    assert params.get("n_modes") == 5
    assert params.get("standardize") is True
    assert params.get("use_coslat") is True
    assert params.get("solver") == "auto"


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_transform(dim, mock_data_array):
    """Test projecting new unseen data onto the components (EOFs/eigenvectors)"""
    data = mock_data_array.isel({dim[0]: slice(1, None)})
    new_data = mock_data_array.isel({dim[0]: slice(0, 1)})

    # Create a xarray DataArray with random data
    model = EOF(n_modes=2, solver="full")
    model.fit(data, dim)
    scores = model.scores()

    # Project data onto the components
    projections = model.transform(data)

    # Check that the projection has the right dimensions
    assert projections.dims == scores.dims, "Projection has wrong dimensions"  # type: ignore

    # Check that the projection has the right data type
    assert isinstance(projections, xr.DataArray), "Projection is not a DataArray"

    # Check that the projection has the right name
    assert projections.name == "scores", (
        f"Projection has wrong name: {projections.name}"
    )

    # Check that the projection's data is the same as the scores
    np.testing.assert_allclose(
        scores.sel(mode=slice(1, 3)), projections.sel(mode=slice(1, 3)), rtol=1e-3
    )

    # Project unseen data onto the components
    new_projections = model.transform(new_data)

    # Check that the projection has the right dimensions
    assert new_projections.dims == scores.dims, "Projection has wrong dimensions"  # type: ignore

    # Check that the projection has the right data type
    assert isinstance(new_projections, xr.DataArray), "Projection is not a DataArray"

    # Check that the projection has the right name
    assert new_projections.name == "scores", (
        f"Projection has wrong name: {new_projections.name}"
    )

    # Ensure that the new projections are not NaNs
    assert np.all(new_projections.notnull().values), "New projections contain NaNs"


@pytest.mark.parametrize("as_list", [False, True])
def test_inverse_transform_preserves_sample_multiindex(as_list):
    feature_index = pd.MultiIndex.from_tuples(
        [("left", 10), ("right", 20)], names=["sensor", "height"]
    )

    def make_data(values, region):
        sample_index = pd.MultiIndex.from_product(
            [[region], range(len(values))], names=["region", "step"]
        )
        coords = xr.Coordinates.from_pandas_multiindex(sample_index, "sample")
        coords.update(xr.Coordinates.from_pandas_multiindex(feature_index, "feature"))
        return xr.DataArray(values, dims=("sample", "feature"), coords=coords)

    def model_input(data):
        return [data] if as_list else data

    train = make_data([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 3.0]], "train")
    first = make_data([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], "first")
    second = make_data([[3.0, 1.0], [5.0, 3.0]], "second")
    model = EOF(n_modes=2, solver="full").fit(model_input(train), dim="sample")
    first_scores = model.transform(model_input(first))
    second_scores = model.transform(model_input(second))

    for scores, expected in (
        (first_scores, first),
        (second_scores, second),
        (model.scores().isel(sample=[3, 0]), train.isel(sample=[3, 0])),
    ):
        reconstructed = model.inverse_transform(scores)
        if as_list:
            [reconstructed] = reconstructed
        xr.testing.assert_allclose(reconstructed, expected)


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_transform_nan_feature(dim, mock_data_array):
    """Test projecting new unseen data onto the components (EOFs/eigenvectors)"""
    data = mock_data_array.isel()

    # Create a xarray DataArray with random data
    model = EOF(n_modes=2, solver="full")
    model.fit(data, dim)

    # Set a new feature to NaN and attempt to project data onto the components
    feature_dims = list(set(data.dims) - set(dim))
    data_missing = data.copy()
    data_missing.loc[{feature_dims[0]: data[feature_dims[0]][0].values}] = np.nan

    # with nan checking, transform should fail if any new features are NaN
    with pytest.raises(ValueError):
        model.transform(data_missing)

    # without nan checking, transform will succeed but be all nan
    model = EOF(n_modes=2, solver="full", check_nans=False)
    model.fit(data, dim)

    data_transformed = model.transform(data_missing)
    assert data_transformed.isnull().all()


@pytest.mark.parametrize(
    "dim, normalized",
    [
        (("time",), True),
        (("lat", "lon"), True),
        (("lon", "lat"), True),
        (("time",), False),
        (("lat", "lon"), False),
        (("lon", "lat"), False),
    ],
)
def test_inverse_transform(dim, mock_data_array, normalized):
    """Test inverse_transform method in EOF class."""

    # instantiate the EOF class with necessary parameters
    eof = EOF(n_modes=20, standardize=True)

    # fit the EOF model
    eof.fit(mock_data_array, dim=dim)
    scores = eof.scores(normalized=normalized)

    # Test with single mode
    scores_selection = scores.sel(mode=1)
    X_rec_1 = eof.inverse_transform(scores_selection)
    assert isinstance(X_rec_1, xr.DataArray)

    # Test with single mode as list
    scores_selection = scores.sel(mode=[1])
    X_rec_1_list = eof.inverse_transform(scores_selection)
    assert isinstance(X_rec_1_list, xr.DataArray)

    # Single mode and list should be equal
    xr.testing.assert_allclose(X_rec_1, X_rec_1_list)

    # Test with all modes
    X_rec = eof.inverse_transform(scores, normalized=normalized)
    assert isinstance(X_rec, xr.DataArray)

    # Check that the reconstructed data has the same dimensions as the original data
    assert set(X_rec.dims) == set(mock_data_array.dims)

    # Reconstructed data should be close to the original data
    orig_dim_order = mock_data_array.dims
    X_rec = X_rec.transpose(*orig_dim_order)
    xr.testing.assert_allclose(mock_data_array, X_rec)


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
@pytest.mark.parametrize("engine", ["h5netcdf", "netcdf4", "zarr"])
def test_save_load(dim, mock_data_array, tmp_path, engine):
    """Test save/load methods in EOF class, ensuring that we can
    roundtrip the model and get the same results when transforming
    data."""
    skip_if_missing_engine(engine)

    original = EOF()
    original.fit(mock_data_array, dim)

    # Save the EOF model
    original.save(tmp_path / "eof", engine=engine)

    # Check that the EOF model has been saved
    assert (tmp_path / "eof").exists()

    # Recreate the model from saved file
    loaded = EOF.load(tmp_path / "eof", engine=engine)

    # Check that the params and DataContainer objects match
    assert original.get_params() == loaded.get_params()
    assert all(key in loaded.data for key in original.data)
    for key in original.data:
        if original.data._allow_compute[key]:
            assert loaded.data[key].equals(original.data[key])
        else:
            # but ensure that input data is not saved by default
            assert loaded.data[key].size <= 1
            assert loaded.data[key].attrs["placeholder"] is True

    # Test that the recreated model can be used to transform new data
    assert np.allclose(
        original.transform(mock_data_array), loaded.transform(mock_data_array)
    )

    # The loaded model should also be able to inverse_transform new data
    assert np.allclose(
        original.inverse_transform(original.scores()),
        loaded.inverse_transform(loaded.scores()),
    )


@pytest.mark.parametrize("engine", ["h5netcdf", "netcdf4"])
def test_netcdf_roundtrip_empty_attribute(mock_data_array, tmp_path, engine):
    skip_if_missing_engine(engine)

    original = EOF()
    original.fit(mock_data_array, "time")
    original.data["components"].attrs["units"] = ""

    path = tmp_path / "eof.nc"
    original.save(path, engine=engine)
    loaded = EOF.load(path, engine=engine)

    assert loaded.data["components"].attrs["units"] == ""
    xr.testing.assert_allclose(loaded.components(), original.components())


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_serialize_deserialize_dataarray(dim, mock_data_array):
    """Test roundtrip serialization when the model is fit on a DataArray."""
    model = EOF()
    model.fit(mock_data_array, dim)
    dt = model.serialize()
    rebuilt_model = EOF.deserialize(dt)
    assert np.allclose(
        model.transform(mock_data_array), rebuilt_model.transform(mock_data_array)
    )


@pytest.mark.parametrize(
    "dim",
    [
        (("time",)),
        (("lat", "lon")),
        (("lon", "lat")),
    ],
)
def test_serialize_deserialize_dataset(dim, mock_dataset):
    """Test roundtrip serialization when the model is fit on a Dataset."""
    model = EOF()
    model.fit(mock_dataset, dim)
    dt = model.serialize()
    rebuilt_model = EOF.deserialize(dt)
    assert np.allclose(
        model.transform(mock_dataset), rebuilt_model.transform(mock_dataset)
    )


def test_complex_input_inverse_transform(mock_complex_data_array):
    """Test that the EOF model can handle complex input data."""

    model = EOF(n_modes=128)
    model.fit(mock_complex_data_array, dim="time")
    scores = model.scores()

    # Test the inverse_transform method
    X_rec = model.inverse_transform(scores)
    assert isinstance(X_rec, xr.DataArray)
    # Check that the reconstructed data has the same dimensions as the original data
    assert set(X_rec.dims) == set(mock_complex_data_array.dims)
    # Reconstructed data should be close to the original data
    xr.testing.assert_allclose(mock_complex_data_array, X_rec)


def test_fit_data_without_coords():
    """Data without coordinates fits like data with default coordinates (#157)."""
    rng = np.random.default_rng(0)
    X = xr.DataArray(rng.normal(size=(30, 4, 5)), dims=("time", "lat", "lon"))
    X_coords = X.assign_coords(time=range(30), lat=range(4), lon=range(5))

    model = EOF(n_modes=2, solver="full").fit(X, dim="time")
    reference = EOF(n_modes=2, solver="full").fit(X_coords, dim="time")

    np.testing.assert_allclose(
        abs(model.components().values), abs(reference.components().values)
    )
    assert model.inverse_transform(model.scores()).dims == X.dims
