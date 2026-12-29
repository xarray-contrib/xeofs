# Contributing

(introduction)=
Welcome! You can report a bug or suggest a feature [here](https://github.com/xarray-contrib/xeofs/issues). 
For a first contribution, follow the steps below.
Already set up? Choose a task in the [developer guide](developer_guide/index.md).

## Create a local copy of the repository

Fork [xeofs](https://github.com/xarray-contrib/xeofs) on GitHub, then replace
`your-user-name` with your GitHub username:

```bash
git clone https://github.com/your-user-name/xeofs.git
cd xeofs
git remote add upstream https://github.com/xarray-contrib/xeofs.git
```

`origin` is your fork; `upstream` is the project repository. For more Git help,
see the [xarray contributing guide](https://docs.xarray.dev/en/stable/contribute/contributing.html#contributing-version-control).

## Set up your development environment

Install [Pixi](https://pixi.prefix.dev/latest/installation/) and run these commands
once from the repository root:

```bash
pixi install --locked
pixi run pre-commit install
pixi run pre-commit install --hook-type commit-msg
```

The default environment in `.pixi/` includes Python 3.11, an editable copy of
xeofs, development tools and the `complete` extras. Use `pixi run` from the
checkout or `pixi shell` for an interactive session.

## Update your local copy

For each contribution, start with a clean working tree and fetch the latest
project changes:

```bash
git fetch upstream
```

## Create a new branch

Choose a descriptive name and branch directly from the updated `upstream/main`:

```bash
git switch --no-track -c my-new-feature upstream/main
```

## Make your changes

Read [Making changes](developer_guide/making_changes.md) before editing.
It covers design decisions, compatibility and documentation.

## Test your changes

Use the [testing guide](developer_guide/testing.md) to choose tests for the
change and the behavior it could affect.

## Submit a pull request

Follow [Pull requests](developer_guide/pull_requests.md) to review your diff,
commit, push to your fork and explain what you verified.
