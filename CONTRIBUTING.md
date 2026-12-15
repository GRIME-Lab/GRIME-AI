# Contributing to GRIME AI

Thank you for your interest in GRIME AI. This guide explains how to report problems, ask questions, and contribute code.

## Report a bug

Open an [issue](https://github.com/GRIME-Lab/GRIME-AI/issues) and include:

- Operating system and version
- GRIME AI version
- Installation method (Conda, Docker, or from source)
- GPU model and CUDA version, if the problem involves training or inference
- The steps that reproduce the problem
- What you expected to happen and what happened instead
- Error messages or log output, and screenshots if the problem is in the graphical interface

## Request a feature

Open an issue that describes the feature, the problem it solves, and how you would use it.

## Ask a question or get help

Open an issue labeled *question*. Check the [project Wiki](https://github.com/GRIME-Lab/GRIME-AI/wiki) first; it covers installation, tutorials, feature overviews, and the command-line interface.

## Contribute code

You do not need access to the GRIME AI repository to contribute. You work in your own copy of the repository (a fork) and submit your changes as a pull request. A maintainer reviews the pull request and merges it into `main`.

### 1. Open an issue

Open an issue to discuss the proposed change before you start work. This avoids duplicated effort and changes that cannot be merged.

### 2. Fork and clone the repository

Click **Fork** at the top of the [GRIME AI repository page](https://github.com/GRIME-Lab/GRIME-AI) to create your copy under your GitHub account. Then clone your fork and connect it to the GRIME AI repository:

```bash
git clone https://github.com/<your-username>/GRIME-AI.git
cd GRIME-AI
git remote add upstream https://github.com/GRIME-Lab/GRIME-AI.git
```

### 3. Set up your environment

Follow [Development Setup](README.md#development-setup) in the README.

### 4. Create a branch

Start from the latest `main` and name the branch for the kind of change:

- `fix/<short-description>` for a bug fix, for example `fix/neon-date-filter`
- `feature/<short-description>` for new functionality, for example `feature/roi-export`

```bash
git checkout main
git pull upstream main
git checkout -b fix/<short-description>
```

### 5. Make your change

Follow the guidelines and use the code map below.

### 6. Run the tests

From the repository root:

```bash
pip install pytest pytest-cov
python -m pytest tests
```

All tests must pass.

### 7. Commit and push

Write a short commit title that says what changed, followed by a blank line and a body that explains why:

```
Fix NEON date filter skipping the last day

The end date was compared as exclusive, so images from the last
day of the selected range were not retrieved. Fixes #123.
```

Push the branch to your fork:

```bash
git push origin fix/<short-description>
```

### 8. Open a pull request

On your fork's GitHub page, click **Compare & pull request**. Set the base repository to `GRIME-Lab/GRIME-AI` and the base branch to `main`. In the description, reference the issue (for example, `Fixes #123`), describe what changed and why, and confirm that the tests pass.

### 9. Review

GitHub Actions runs the tests on your pull request, and the result appears on the pull request page. If this is your first contribution, the run starts after a maintainer approves it. A maintainer reviews the pull request and may ask for changes. To update the pull request, commit to the same branch and push again. If `main` has moved on, bring your branch up to date:

```bash
git fetch upstream
git merge upstream/main
```

## Guidelines

- Follow the existing code style and file organization.
- Include the standard file header used in existing source files.
- Edit `.ui` files with Qt Creator. Never edit the generated `_ui.py` files; they are overwritten during the build.
- Put tuning values in settings or parameters rather than hard-coding them in the code.
- Keep each pull request focused on one change.
- Update the documentation when you add or change a feature.

## Code map

| Folder | Contents |
|---|---|
| `src/GRIME_AI/` | Main application (`main.py`), command-line interface, image triage, feature extraction, composite slices, and shared modules |
| `src/GRIME_AI/usgs/` | USGS HIVIS imagery and hydrological data retrieval |
| `src/GRIME_AI/phenocam/` | PhenoCam Network retrieval |
| `src/GRIME_AI/neon/` | NEON imagery and data product retrieval |
| `src/GRIME_AI/ml_core/` | Segmentation model training and inference (SAM 2, SAM 3, SegFormer, cascade), datasets, augmentation, and model cards |
| `src/GRIME_AI/dialogs/` | Dialogs of the graphical interface, one subfolder per dialog (for example `ML_image_processing/` for training and segmentation) |
| `src/GRIME_AI/geomaps/` | Site maps and regional weather station networks |
| `src/GRIME_AI/utils/` | Shared utilities (visualization, site configuration, themes, window helpers) |
| `src/GRIME_AI/resources/` | Icons, splash screens, map files, and `.ui` files |
| `src/SAGE/` | SAGE annotation tool |
| `tests/` | Automated tests (see the [test catalog](tests/README.md)) |
| `recipe/` | Conda and Docker build recipes |
| `.github/workflows/` | GitHub Actions workflows for tests, nightly builds, and releases |

## Tests

Include tests for new functionality. Tests are in `tests/grime_ai/`, shared fixtures are in `tests/conftest.py`, and test data files are in `tests/grime_ai/data/`. Add each new test to the [test catalog](tests/README.md).

## License

GRIME AI is released under the [Apache 2.0 License](LICENSE). By contributing, you agree that your contributions are licensed under the same terms.
