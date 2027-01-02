import pytest
import xarray as xr

from xeofs.preprocessing.multi_index_converter import (
    MultiIndexConverter,
)

from ..utilities import data_has_multiindex, data_is_dask

# =============================================================================
# GENERALLY VALID TEST CASES
# =============================================================================
N_SAMPLE_DIMS = [1, 2]
N_FEATURE_DIMS = [1, 2]
INDEX_POLICY = ["index", "multiindex"]
NAN_POLICY = ["no_nan"]
DASK_POLICY = ["no_dask", "dask"]
SEED = [0]

VALID_TEST_DATA = [
    (ns, nf, index, nan, dask)
    for ns in N_SAMPLE_DIMS
    for nf in N_FEATURE_DIMS
    for index in INDEX_POLICY
    for nan in NAN_POLICY
    for dask in DASK_POLICY
]


@pytest.mark.parametrize(
    "synthetic_dataarray",
    VALID_TEST_DATA,
    indirect=["synthetic_dataarray"],
)
def test_transform(synthetic_dataarray):
    converter = MultiIndexConverter()
    converter.fit(synthetic_dataarray)
    transformed_data = converter.transform(synthetic_dataarray)

    is_dask_before = data_is_dask(synthetic_dataarray)
    is_dask_after = data_is_dask(transformed_data)

    # Transforming doesn't change the dask-ness of the data
    assert is_dask_before == is_dask_after

    # Transforming removes MultiIndex
    assert data_has_multiindex(transformed_data) is False

    # Result is robust to calling the method multiple times
    transformed_data = converter.transform(synthetic_dataarray)
    assert data_has_multiindex(transformed_data) is False

    # Transforming data twice won't change the data
    transformed_data2 = converter.transform(transformed_data)
    assert data_has_multiindex(transformed_data2) is False
    assert transformed_data.identical(transformed_data2)


@pytest.mark.parametrize(
    "synthetic_dataarray",
    VALID_TEST_DATA,
    indirect=["synthetic_dataarray"],
)
def test_inverse_transform_data(synthetic_dataarray):
    converter = MultiIndexConverter()
    converter.fit(synthetic_dataarray)
    transformed_data = converter.transform(synthetic_dataarray)
    inverse_transformed_data = converter.inverse_transform_data(transformed_data)

    is_dask_before = data_is_dask(synthetic_dataarray)
    is_dask_after = data_is_dask(transformed_data)

    # Transforming doesn't change the dask-ness of the data
    assert is_dask_before == is_dask_after

    has_multiindex_before = data_has_multiindex(synthetic_dataarray)
    has_multiindex_after = data_has_multiindex(inverse_transformed_data)

    assert inverse_transformed_data.identical(synthetic_dataarray)
    assert has_multiindex_before == has_multiindex_after


@pytest.mark.filterwarnings(
    "error:Deleting a single level of a MultiIndex is deprecated:FutureWarning"
)
def test_stacked_multiindex_roundtrip():
    data = xr.DataArray(
        [[1, 2], [3, 4]],
        dims=("lat", "lon"),
        coords={"lat": [30, -30], "lon": [0, 10], "region": ("lat", ["N", "S"])},
    ).stack(point=("lat", "lon"))
    expected = xr.DataArray(
        [1, 2, 3, 4],
        dims="point",
        coords={"point": [0, 1, 2, 3], "region": ("point", ["N", "N", "S", "S"])},
    )

    converter = MultiIndexConverter()
    transformed = converter.fit_transform(data)

    xr.testing.assert_identical(transformed, expected)
    xr.testing.assert_identical(converter.inverse_transform_data(transformed), data)
