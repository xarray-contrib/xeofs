import copy
import pickle

import xarray as xr

from xeofs.data_container import DataContainer


def test_data_container_pickle_roundtrip():
    dc = DataContainer()
    da1 = xr.DataArray([1, 2, 3], dims=("x",))
    da2 = xr.DataArray([4, 5, 6], dims=("x",))
    dc.add(da1, "a", allow_compute=True)
    dc.add(da2, "b", allow_compute=False)

    restored = pickle.loads(pickle.dumps(dc))
    assert list(restored.keys()) == ["a", "b"]
    xr.testing.assert_identical(restored["a"], da1)
    xr.testing.assert_identical(restored["b"], da2)
    assert restored._allow_compute == {"a": True, "b": False}


def test_data_container_deepcopy():
    dc = DataContainer()
    da = xr.DataArray([1, 2, 3], dims=("x",))
    dc.add(da, "a", allow_compute=False)

    copied = copy.deepcopy(dc)
    xr.testing.assert_identical(copied["a"], da)
    assert copied._allow_compute == {"a": False}
