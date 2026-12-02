# Repository Guidelines

## Project Structure

This is currently a planning-stage ChainAlign reproduction project. `requirements.md` records the course requirements, `docs/plan.md` describes the proposed work and repository layout, and `docs/2026.wmt-main.11.pdf` is the paper reference. The planned `src/`, `tests/`, `data/`, `notebooks/`, `experiments/`, and `reports/` directories do not exist yet. As implementation begins, organize Python modules by pipeline stage (data, embedding/seeding, chaining, extension, and evaluation) and keep tests in a matching `tests/` tree.

## Build, Test, and Development

There is no executable package, dependency manifest, or test runner in the current checkout, so no build or run command is available yet. When adding the first runnable code, add setup and usage commands to a README and commit the dependency manifest with it. `python -m pytest` is a suitable proposed test command once pytest and tests are added; do not treat it as currently configured.

## Coding Style and Naming

For planned Python code, use four-space indentation, `snake_case` modules and functions, and `PascalCase` classes. Keep modules focused on their pipeline stage, make preprocessing and evaluation steps reproducible, and document deviations from the paper. No formatter or linter is configured yet; adopt one in the project setup before making it a required check.

## Testing and Data

Add focused tests for normalization, segmentation, candidate generation, chain ordering, extension, and metrics as those modules are implemented. For small cases, compare sparse chaining against the exhaustive dynamic-programming reference proposed in the plan. Record dataset source, license, preprocessing choices, split definitions, and random seeds. Use the same gold data and test split for comparisons; never tune on the test set. Keep credentials, restricted source data, and large generated outputs out of Git.

## Commits and Pull Requests

This checkout has no Git metadata or history, so existing commit conventions cannot be determined. Until the team sets a standard, use short imperative messages such as `feat: add chaining` or `docs: clarify data sources`. Keep changes focused. A pull request should explain the affected pipeline stage, link relevant work, list commands actually run and results, and include plots or screenshots when they clarify an experiment.
