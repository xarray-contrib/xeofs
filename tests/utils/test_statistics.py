import numpy as np
import pytest
import xarray as xr

statsmodels_multitest = pytest.importorskip("statsmodels.stats.multitest")

from xeofs.cross import CPCCA
from xeofs.utils.constants import MULTIPLE_TESTS
from xeofs.utils.optional.statistics import _multipletests


@pytest.mark.parametrize("method", MULTIPLE_TESTS)
def test_multipletests_forwards_method_and_alpha(method):
    pvals = np.array(
        [
            [0.001, 0.01, 0.04, 0.2, 0.8],
            [0.005, 0.02, 0.03, 0.15, 0.5],
        ]
    ).T
    da = xr.DataArray(pvals, dims=("feature", "mode"))

    alpha = 0.01
    rej, pvals_corr = _multipletests(da, dim="feature", alpha=alpha, method=method)

    for mode_idx in range(pvals.shape[1]):
        expected_rej, expected_pvals, _, _ = statsmodels_multitest.multipletests(
            pvals[:, mode_idx], alpha=alpha, method=method
        )
        np.testing.assert_array_equal(rej.isel(mode=mode_idx).values, expected_rej)
        np.testing.assert_allclose(
            pvals_corr.isel(mode=mode_idx).values, expected_pvals
        )


def test_multipletests_forwards_extra_kwargs():
    pvals = np.array([0.001, 0.02, 0.04, 0.2, 0.8])
    da = xr.DataArray(pvals, dims=("feature",))

    rej, pvals_corr = _multipletests(
        da, dim="feature", alpha=0.05, method="fdr_bh", is_sorted=True
    )
    expected_rej, expected_pvals, _, _ = statsmodels_multitest.multipletests(
        pvals, alpha=0.05, method="fdr_bh", is_sorted=True
    )
    np.testing.assert_array_equal(rej.values, expected_rej)
    np.testing.assert_allclose(pvals_corr.values, expected_pvals)


def test_cpcca_homogeneous_patterns_uses_requested_correction():
    rng = np.random.default_rng(123)
    X = xr.DataArray(
        rng.normal(size=(200, 10)),
        dims=("sample", "feature"),
        coords={"sample": np.arange(200), "feature": np.arange(10)},
    )
    Y = xr.DataArray(
        rng.normal(size=(200, 10)),
        dims=("sample", "feature"),
        coords={"sample": np.arange(200), "feature": np.arange(10)},
    )

    model = CPCCA(n_modes=2, alpha=1.0, use_pca=False)
    model.fit(X, Y, "sample")

    _, (raw_p1, _) = model.homogeneous_patterns(correction=None)
    _, (bh_p1, _) = model.homogeneous_patterns(correction="fdr_bh")
    _, (bonf_p1, _) = model.homogeneous_patterns(correction="bonferroni")

    for mode in raw_p1.mode.values:
        raw = raw_p1.sel(mode=mode).values
        _, expected_bh, _, _ = statsmodels_multitest.multipletests(raw, method="fdr_bh")
        _, expected_bonf, _, _ = statsmodels_multitest.multipletests(
            raw, method="bonferroni"
        )
        np.testing.assert_allclose(bh_p1.sel(mode=mode).values, expected_bh)
        np.testing.assert_allclose(bonf_p1.sel(mode=mode).values, expected_bonf)
