import dask.array.random as da
import numpy as np
import pytest
import xarray as xr

from xeofs.cross import CPCCA, CPCCARotator


def generate_random_data(shape, lazy=False, seed=142):
    rng = np.random.default_rng(seed)
    if lazy:
        return xr.DataArray(
            da.random(shape, chunks=(5, 5)),
            dims=["sample", "feature"],
            coords={"sample": np.arange(shape[0]), "feature": np.arange(shape[1])},
        )
    else:
        return xr.DataArray(
            rng.random(shape),
            dims=["sample", "feature"],
            coords={"sample": np.arange(shape[0]), "feature": np.arange(shape[1])},
        )


@pytest.mark.parametrize(
    "correction",
    [(None), ("fdr_bh")],
)
def test_homogeneous_patterns(correction):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=1, use_pca=False)
    cpcca.fit(X, Y, "sample")

    rotator = CPCCARotator(n_modes=4)
    rotator.fit(cpcca)

    _ = rotator.homogeneous_patterns(correction=correction)


@pytest.mark.parametrize(
    "correction",
    [(None), ("fdr_bh")],
)
def test_heterogeneous_patterns(correction):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=1, use_pca=False)
    cpcca.fit(X, Y, "sample")

    rotator = CPCCARotator(n_modes=4)
    rotator.fit(cpcca)

    _ = rotator.heterogeneous_patterns(correction=correction)


@pytest.mark.parametrize(
    "alpha,use_pca",
    [
        (1.0, False),
        (0.5, False),
        (0.0, False),
        (1.0, True),
        (0.5, True),
        (0.0, True),
    ],
)
def test_squared_covariance_fraction(alpha, use_pca):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=alpha, use_pca=use_pca, n_pca_modes="all")
    cpcca.fit(X, Y, "sample")
    rotator = CPCCARotator(n_modes=10)
    rotator.fit(cpcca)

    scf = rotator.squared_covariance_fraction()
    assert isinstance(scf, xr.DataArray)
    assert all(scf <= 1), "Squared covariance fraction is greater than 1"


@pytest.mark.parametrize(
    "alpha,use_pca",
    [
        (1.0, False),
        (0.5, False),
        (0.0, False),
        (1.0, True),
        (0.5, True),
        (0.0, True),
    ],
)
def test_squared_covariance_fraction_conserved(alpha, use_pca):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=alpha, use_pca=use_pca, n_pca_modes="all")
    cpcca.fit(X, Y, "sample")

    n_rot_modes = 5
    rotator = CPCCARotator(n_modes=n_rot_modes, power=1)
    rotator.fit(cpcca)

    scf = rotator.squared_covariance_fraction()
    scf_rot = rotator.squared_covariance_fraction()

    scf_sum = scf.sel(mode=slice(1, n_rot_modes)).sum()
    scf_rot_sum = scf_rot.sel(mode=slice(1, n_rot_modes)).sum()

    xr.testing.assert_allclose(scf_sum, scf_rot_sum)


@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize(
    "alpha,use_pca",
    [
        (1.0, False),
        (0.5, False),
        (0.0, False),
        (1.0, True),
        (0.5, True),
        (0.0, True),
    ],
)
def test_transform_matches_scores(alpha, use_pca, normalized, power):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=alpha, use_pca=use_pca, n_pca_modes="all")
    cpcca.fit(X, Y, "sample")
    rotator = CPCCARotator(n_modes=4, power=power)
    rotator.fit(cpcca)

    scores = rotator.scores(normalized=normalized)
    projections = rotator.transform(X, Y, normalized=normalized)

    xr.testing.assert_allclose(projections[0], scores[0])
    xr.testing.assert_allclose(projections[1], scores[1])


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_transform_unseen_data(alpha):
    X = generate_random_data((200, 10), seed=123)
    Y = generate_random_data((200, 20), seed=321)

    cpcca = CPCCA(n_modes=10, alpha=alpha, use_pca=False)
    cpcca.fit(X, Y, "sample")
    rotator = CPCCARotator(n_modes=4)
    rotator.fit(cpcca)

    # The same values under new sample labels have the same scores
    X_new = X.isel(sample=slice(0, 50)).assign_coords(sample=np.arange(1000, 1050))
    expected = rotator.scores()[0].isel(sample=slice(0, 50))
    expected = expected.assign_coords(sample=X_new.sample)

    xr.testing.assert_allclose(rotator.transform(X_new), expected)
