# CI/CD Plan

We use GitHub Actions because the repository is already on GitHub and it needs no server to maintain. Jenkins would work the same way but someone would have to host it.

The pipeline is in [.github/workflows/ci.yml](../.github/workflows/ci.yml).

## Continuous integration

On every push and pull request to `main`, GitHub Actions:

1. Sets up Python 3.11 on Ubuntu.
2. Installs CPU-only PyTorch and the project requirements.
3. Runs the full test suite (`pytest`, see [TEST_PLAN.md](TEST_PLAN.md)).
4. Builds the pydoc documentation.

A pull request should only be merged when this check passes.

## Continuous delivery

After the tests pass on a push to `main`, the `deploy-docs` job publishes the generated documentation to the repository's GitHub Pages site, so the docs always match the latest tested code. This needs a one-time setting: Settings → Pages → Source → **GitHub Actions**.

## Manual steps

- **Training** needs a GPU for hours, and GitHub's free runners are CPU-only. We train with `scripts/train.py` on Google Colab or a team member's GPU.
- **Model evaluation** on the test split is run with `scripts/evaluate.py` when a new model is trained. A model is made the default only if it meets the criteria in the test plan.
- **Live camera and video tests** need a camera and a person to check the output (manual tests in the test plan).
