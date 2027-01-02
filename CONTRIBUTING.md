# Contributing to Heretic

The cleanest and simplest fix / change that works exactly as we
wanted without any unnecessary bloat, quality compromises or unintentional
edge-cases is what we work with. Keep the scope of the PR and its changes
to one thing only, for example: supporting a new model type, fixing an issue,
improving something, adding a new feature etc. Unless any other changes are
somehow linked or necessarily required, only then they should be applied.

## Pull requests

The `master` branch is protected by GitHub rulesets.

All changes to the `master` branch, including changes made by maintainers
with write access, must go through a GitHub pull request.
Always open an Issue or a PR for your work.

Individual commits in PR branches must be **signed** by their authors (GPG or SSH).

## Merging and commit history

PRs are merged with the **Squash and merge** method using the **"Pull request title and commit details"**
commit message format. All commits from a PR branch are squashed into a single commit
on the `master` branch, usually named after the PR title, with the details of the
individual branch commits in the commit body.

That is why every commit message on `master` includes its PR number,
for example `(#191)` at the end. The resulting commit on `master` is
signed by GitHub's verified signature. Depending on co-authors (if any),
GitHub may show it as **Verified** or **Partially verified**.

## Local checks

Install dependencies with `uv sync`, then check your changes before opening a PR:

```sh
uv run ruff format --check .
uv run ruff check --extend-select I .
uv run ty check --error-on-warning .
uv run python -m unittest discover -s tests -p 'test_*.py'
```

## Useful documenations to consider

1. [SECURITY.md](SECURITY.md)
2. [tests/README.md](tests/README.md)
