# Developing xeofs

xeofs is a scientific Python library for scalable dimensionality reduction
on labeled data using xarray and Dask.

## Design principles

- Prioritize scientific correctness, then performance, then maintainability.
- Allow scientifically sound approximations such as randomized SVD.
- Preprocessing delivers 2D (sample, feature) arrays to models.
- Preserve xarray dimensions, coordinates and meaningful metadata at public boundaries.
- Aim for lazy Dask execution while respecting existing eager defaults.
- Design for datasets larger than available memory.

## Read by activity

Combine the relevant guides. Read-only exploration needs no implementation
workflow. If exploration turns into editing, read **Making changes** first.

- Understand the architecture or discuss design: [Architecture](docs/content/developer_guide/architecture.md).
- Before editing the repository: [Making changes](docs/content/developer_guide/making_changes.md).
- Investigate or change preprocessing: [Preprocessing](docs/content/developer_guide/internals/preprocessing.md).
- Implement or extend a model: [Model implementation](docs/content/developer_guide/internals/model_implementation.md).
- Write, change or assess tests: [Testing](docs/content/developer_guide/testing.md).
- Prepare or review a PR: [Pull requests](docs/content/developer_guide/pull_requests.md).
