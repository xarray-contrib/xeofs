# Pull requests

Keep each pull request (PR) focused on one purpose. Split independent
design decisions when they can be reviewed separately. Judge size by
the complexity of those decisions.

## Review the change

Read the complete diff against the target branch. For a branch based on a
fork's `upstream/main`, `git diff upstream/main...HEAD` shows committed
changes. Check `git status`, staged and unstaged diffs, and new files too.
Remove temporary artifacts and unrelated edits. Simplify where possible
while preserving [scientific correctness and performance](architecture.md).

Compare the diff with the original issue. Check that the [tests](testing.md)
would catch the relevant failures and the public documentation describes
the resulting behavior. For consequential changes, consider an independent
review by another agent where available, with the issue, diff and project
guidance.

## Explain the evidence

State the problem, why the approach works and which checks you ran. For
nontrivial changes, name the plausible error the tests catch, neighboring
cases checked, verification gaps and decisions needing maintainer judgment.
Include only the evidence relevant to the change:

| Change | Evidence |
| --- | --- |
| Numerical | Derivation, independent reference or mathematical property; reasons for tolerance changes. |
| Lazy execution | Where you monitored task execution and what ran before explicit computation. |
| Performance | Complexity, peak memory and lazy behavior. For claimed improvements or significant trade-offs, give a reproducible measurement with shape, dtype, chunks and environment. Label unmeasured projections. |
| Public API | Compatibility implications, affected public tests and updated user documentation. |

CI checks the Python and dependency matrix, README examples, lint,
formatting, coverage reporting, package builds and PR title. Maintainers
weigh scientific assumptions, trade-offs and compatibility decisions.

## Submit from a fork

Stage the intended files by path, review `git diff --cached` and use
[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)
for commits and the PR title. For example:

```bash
git commit -m "fix: preserve sample coordinates in projections"
git push -u origin my-new-feature
```

On GitHub choose **Compare & pull request** and target `xarray-contrib/xeofs`
on `main`. Check the title and description against the final diff. The title
can become the squash commit: release automation on `main` uses `fix:` and
`perf:` for patches, `feat:` for minor releases and `!` (as in `feat!:`) for
breaking changes. Use `chore:` for maintenance that needs no release.
