# Changelog

## [Unreleased]

### Added

- Local ten-iteration runtime benchmark with a JSON timing estimate (`scripts/benchmark_runtime.py`).
- Ten-iteration Colab benchmark mode and a Drive timing estimate.
- English and Turkish getting-started guides for local and Colab workflows.

### Changed

- Applied the AI4BE project name consistently across the documentation, Colab notebook and generated report.
- Adopted the Python `src/` package layout with distinct modeling, experiment and reporting modules.
- Replaced numbered script and result names with descriptive commands and artifact names.

### Fixed

- Recorded the Group 12 algorithm assignments and actual optimizer classes separately in the local configuration, run settings, results and report.

## [0.1.0] - 2026-12-12

### Added

- Bilingual project and architecture documentation.
- Python 3.12 setup, regression checks and repeatable submission generation.

### Changed

- Organized source data, project code, experiments and legacy outputs by purpose.
- Moved group identity information to local configuration.
- Isolated quick runs and full runs under the runs directory.

### Fixed

- Assigned matching input profiles to the same holdout partition and cross-validation group.
- Passed optimizer seeds explicitly and protected GA parents from in-place mutation.
- Verified recorded optimizer choices against their objective values and convergence history.
