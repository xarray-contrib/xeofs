"""Save/load round trips of models fitted on a Dataset (#242).

The save/load tests of the individual models fit the models on a DataArray.
"""

import pytest
import xarray as xr

from xeofs.cross import (
    CCA,
    CPCCA,
    MCA,
    RDA,
    HilbertCPCCA,
    HilbertMCA,
    HilbertMCARotator,
    MCARotator,
)
from xeofs.single import EOF, POP, EOFRotator, HilbertEOF, SparsePCA

from ..utilities import skip_if_missing_engine

ENGINES = ["h5netcdf", "netcdf4", "zarr"]

SINGLE_SET_MODELS = {
    "EOF": lambda X: EOF(n_modes=2).fit(X, "time"),
    "EOFRotator": lambda X: EOFRotator(n_modes=2).fit(EOF(n_modes=3).fit(X, "time")),
    "SparsePCA": lambda X: SparsePCA(n_modes=2).fit(X, "time"),
    "POP": lambda X: POP(n_modes=2).fit(X, "time"),
}

CROSS_SET_MODELS = {
    "CCA": lambda X, Y: CCA(n_modes=2).fit(X, Y, "time"),
    "CPCCA": lambda X, Y: CPCCA(n_modes=2).fit(X, Y, "time"),
    "MCA": lambda X, Y: MCA(n_modes=2).fit(X, Y, "time"),
    "RDA": lambda X, Y: RDA(n_modes=2).fit(X, Y, "time"),
    "MCARotator": lambda X, Y: MCARotator(n_modes=2).fit(
        MCA(n_modes=3).fit(X, Y, "time")
    ),
    "HilbertCPCCA": lambda X, Y: HilbertCPCCA(n_modes=2).fit(X, Y, "time"),
    "HilbertMCARotator": lambda X, Y: HilbertMCARotator(n_modes=2).fit(
        HilbertMCA(n_modes=3).fit(X, Y, "time")
    ),
}


def save_and_load(model, path, engine):
    """Save a fitted model and load it again with the same engine."""
    skip_if_missing_engine(engine)
    if model.uses_complex and engine == "netcdf4":
        pytest.skip("netCDF4 does not support complex numbers")

    model.save(path, engine=engine)
    assert path.exists()
    return type(model).load(path, engine=engine)


def assert_same_model_data(original, loaded):
    """Check that the params and DataContainer objects match."""
    assert original.get_params() == loaded.get_params()
    assert all(key in loaded.data for key in original.data)
    for key in original.data:
        if original.data._allow_compute[key]:
            assert loaded.data[key].equals(original.data[key])
        else:
            # but ensure that input data is not saved by default
            assert loaded.data[key].size <= 1
            assert loaded.data[key].attrs["placeholder"] is True


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model_name", SINGLE_SET_MODELS)
def test_save_load_single_set_model(model_name, engine, mock_dataset, tmp_path):
    original = SINGLE_SET_MODELS[model_name](mock_dataset)
    loaded = save_and_load(original, tmp_path / "model", engine)

    assert_same_model_data(original, loaded)
    xr.testing.assert_allclose(original.components(), loaded.components())
    xr.testing.assert_allclose(
        original.transform(mock_dataset), loaded.transform(mock_dataset)
    )


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("model_name", CROSS_SET_MODELS)
def test_save_load_cross_set_model(model_name, engine, mock_dataset, tmp_path):
    pytest.importorskip("statsmodels")
    X, Y = mock_dataset, mock_dataset
    original = CROSS_SET_MODELS[model_name](X, Y)
    loaded = save_and_load(original, tmp_path / "model", engine)

    assert_same_model_data(original, loaded)
    for comps_original, comps_loaded in zip(original.components(), loaded.components()):
        xr.testing.assert_allclose(comps_original, comps_loaded)

    # Hilbert models do not support `transform`
    if not isinstance(original, HilbertCPCCA):
        for scores_original, scores_loaded in zip(
            original.transform(X, Y), loaded.transform(X, Y)
        ):
            xr.testing.assert_allclose(scores_original, scores_loaded)


@pytest.mark.parametrize(
    "make_model",
    [
        lambda X: HilbertEOF(n_modes=2).fit(X, "time"),
        lambda X: POP(n_modes=2).fit(X, "time"),
    ],
    ids=["HilbertEOF", "POP"],
)
def test_save_complex_model_netcdf4_raises_clear_error(
    make_model, mock_dataset, tmp_path
):
    model = make_model(mock_dataset)
    out = tmp_path / "complex_model.nc"
    with pytest.raises(ValueError, match="netcdf4.*zarr.*h5netcdf"):
        model.save(out, engine="netcdf4")
    assert not out.exists()
