import re
from importlib.metadata import metadata
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from dask.callbacks import Callback

import xeofs

from .utilities import skip_if_missing_engine

PAPER_URL = "https://doi.org/10.21105/joss.06060"


def test_cite_matches_preferred_citation(capsys):
    cff = (Path(__file__).resolve().parents[1] / "CITATION.cff").read_text()
    preferred_citation = cff.split("\npreferred-citation:\n", maxsplit=1)[1]
    paper_doi = re.search(r"^  doi: (\S+)$", preferred_citation, re.MULTILINE)[1]

    bibtex = xeofs.cite()

    assert bibtex.startswith("@article{")
    assert re.search(r"^\s*doi\s*=\s*\{([^}]+)\}", bibtex, re.MULTILINE)[1] == paper_doi
    assert capsys.readouterr() == ("", "")


def test_citation_discovery():
    assert "cite" in xeofs.__all__
    assert "cite()" in xeofs.__doc__
    assert PAPER_URL in xeofs.__doc__
    assert f"citation, {PAPER_URL}" in metadata("xeofs").get_all("Project-URL")


@pytest.fixture
def field():
    return xr.DataArray(
        np.random.default_rng(42).normal(size=(24, 5)),
        dims=("time", "site"),
        coords={"time": np.arange(24), "site": list("abcde")},
        name="temperature",
    )


def assert_provenance(obj):
    assert obj.attrs["software"] == "xeofs"
    assert obj.attrs["version"] == xeofs.__version__
    assert obj.attrs["software_citation"] == PAPER_URL


def test_single_set_citation(field):
    model = xeofs.single.EOF(n_modes=2).fit(field, dim="time")
    assert_provenance(model)
    assert_provenance(model.components())
    assert_provenance(model.scores(normalized=True))
    assert_provenance(model.explained_variance_ratio())
    assert_provenance(model.inverse_transform(model.scores()))

    dataset_model = xeofs.single.EOF(n_modes=2).fit(field.to_dataset(), dim="time")
    assert_provenance(dataset_model.components()["temperature"])


def test_cross_set_citation(field):
    pytest.importorskip("statsmodels")
    other = field.roll(time=1).rename("precipitation")
    model = xeofs.cross.MCA(n_modes=2, use_pca=False).fit([field], other, dim="time")
    rotated = xeofs.cross.MCARotator(n_modes=2).fit(model)

    for analysis in (model, rotated):
        assert_provenance(analysis)
        (left,), right = analysis.components()
        assert_provenance(left)
        assert_provenance(right)
        for scores in analysis.scores():
            assert_provenance(scores)


def test_eof_rotator_and_bootstrapper_citation(field):
    model = xeofs.single.EOF(n_modes=2).fit(field, dim="time")
    rotator = xeofs.single.EOFRotator(n_modes=2).fit(model)
    bootstrapper = xeofs.validation.EOFBootstrapper(n_bootstraps=2, seed=7)
    bootstrapper.fit(model)

    for analysis in (rotator, bootstrapper):
        assert_provenance(analysis)
        assert_provenance(analysis.components())
        assert_provenance(analysis.scores())


def test_multi_set_citation(field):
    model = xeofs.multi.CCA(n_modes=2, pca=True, init_pca_modes=field.sizes["site"])
    model.fit([field, field.roll(time=1), field.roll(time=2)], dim="time")
    assert_provenance(model)
    # With PCA enabled, weights inherit provenance from the internal EOF components.
    for weights in model.weights():
        assert_provenance(weights)


def test_citation_preserves_lazy_results(field):
    model = xeofs.single.EOF(n_modes=2, compute=False, check_nans=False, solver="full")
    tasks = []
    with Callback(pretask=lambda key, *args: tasks.append(key)):
        model.fit(field.chunk({"time": 8}), dim="time")
        scores = model.scores(normalized=True)
        assert_provenance(scores)

    assert not tasks
    assert scores.chunks is not None
    expected = xeofs.single.EOF(n_modes=2, solver="full").fit(field, dim="time")
    xr.testing.assert_allclose(scores.compute(), expected.scores(normalized=True))


@pytest.mark.parametrize("engine", ["zarr", "netcdf4", "h5netcdf"])
@pytest.mark.parametrize("legacy", [False, True])
def test_citation_in_saved_results(field, tmp_path, engine, legacy):
    skip_if_missing_engine(engine)
    model = xeofs.single.EOF(n_modes=2).fit(field, dim="time")
    if legacy:
        # Simulate the result metadata written by a release before this attribute.
        for result in model.data.values():
            result.attrs.pop("software_citation")
            result.attrs["version"] = "3.0.13"

    path = tmp_path / "model"
    model.save(path, engine=engine)
    loaded = xeofs.single.EOF.load(path, engine=engine)

    scores = loaded.scores()
    xr.testing.assert_allclose(scores, model.scores())
    if legacy:
        assert "software_citation" not in scores.attrs
        assert scores.attrs["version"] == "3.0.13"
    else:
        assert_provenance(scores)
