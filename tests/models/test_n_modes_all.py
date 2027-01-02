import numpy as np
import pytest
import xarray as xr

import xeofs as xe

from ..utilities import skip_if_missing_engine


@pytest.fixture
def small_data():
    rng = np.random.default_rng(42)
    return xr.DataArray(
        rng.normal(size=(15, 3, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(15), "lat": [0, 1, 2], "lon": [0, 1]},
    )


@pytest.fixture
def small_data_pair():
    rng = np.random.default_rng(7)
    X = xr.DataArray(
        rng.normal(size=(15, 3, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(15), "lat": [0, 1, 2], "lon": [0, 1]},
    )
    Y = xr.DataArray(
        rng.normal(size=(15, 2, 2)),
        dims=("time", "lat", "lon"),
        coords={"time": np.arange(15), "lat": [0, 1], "lon": [0, 1]},
    )
    return X, Y


@pytest.mark.parametrize(
    "model_cls",
    [xe.single.EOF, xe.single.ComplexEOF, xe.single.HilbertEOF],
)
def test_eof_family_n_modes_all(small_data, model_cls):
    model_all = model_cls(n_modes="all")
    model_all.fit(small_data, dim="time")
    assert model_all.components().sizes["mode"] == 6
    assert model_all.scores().sizes["mode"] == 6

    model_int = model_cls(n_modes=6)
    model_int.fit(small_data, dim="time")
    xr.testing.assert_allclose(model_all.components(), model_int.components())
    xr.testing.assert_allclose(model_all.scores(), model_int.scores())


def test_eof_n_modes_all_save_load(small_data, tmp_path):
    skip_if_missing_engine("zarr")
    model = xe.single.EOF(n_modes="all")
    model.fit(small_data, dim="time")
    path = tmp_path / "eof_all.zarr"
    model.save(str(path), engine="zarr")
    loaded = xe.single.EOF.load(str(path), engine="zarr")
    assert loaded.get_params()["n_modes"] == "all"
    xr.testing.assert_allclose(loaded.components(), model.components())
    xr.testing.assert_allclose(loaded.scores(), model.scores())


def test_eof_rotator_n_modes_all(small_data):
    model = xe.single.EOF(n_modes="all")
    model.fit(small_data, dim="time")
    rotator = xe.single.EOFRotator(n_modes="all")
    rotator.fit(model)
    assert rotator.components().sizes["mode"] == 6
    assert rotator.transform(small_data).sizes["mode"] == 6


def test_extended_eof_n_modes_all(small_data):
    model = xe.single.ExtendedEOF(n_modes="all", tau=1, embedding=2)
    model.fit(small_data, dim="time")
    assert model.components().sizes["mode"] == 12


def test_opa_n_modes_all(small_data):
    model = xe.single.OPA(n_modes="all", tau_max=2, n_pca_modes="all")
    model.fit(small_data, dim="time")
    assert model.components().sizes["mode"] == 6


def test_sparse_pca_n_modes_all(small_data):
    model = xe.single.SparsePCA(n_modes="all", random_state=42)
    model.fit(small_data, dim="time")
    assert model.components().sizes["mode"] == 6


@pytest.mark.parametrize("model_cls", [xe.cross.MCA, xe.cross.CCA, xe.cross.CPCCA])
def test_cross_models_n_modes_all(small_data_pair, model_cls):
    pytest.importorskip("statsmodels")
    X, Y = small_data_pair
    model_all = model_cls(n_modes="all", use_pca=False)
    model_all.fit(X, Y, dim="time")
    comps1, comps2 = model_all.components()
    assert comps1.sizes["mode"] == 4
    assert comps2.sizes["mode"] == 4


def test_mca_rotator_n_modes_all(small_data_pair):
    pytest.importorskip("statsmodels")
    X, Y = small_data_pair
    model = xe.cross.MCA(n_modes="all", use_pca=False)
    model.fit(X, Y, dim="time")
    rotator = xe.cross.MCARotator(n_modes="all")
    rotator.fit(model)
    comps1, comps2 = rotator.components()
    assert comps1.sizes["mode"] == 4
    assert comps2.sizes["mode"] == 4
    s1, s2 = rotator.transform(X, Y)
    assert s1.sizes["mode"] == 4
    assert s2.sizes["mode"] == 4
