# AI4BE — AI for Built Environments

**English** · [Türkçe](README.tr.md) · [Getting started](docs/GETTING_STARTED.md)

This CSE443 / CE471 Assignment 1 project predicts energy use intensity (EUI) and operational energy (OE) from BIM simulation data using Ridge linear regression, M5 Prime and Random Forest. [Assignment architecture](docs/ARCHITECTURE.md)

## Set up and check

Use Python 3.12. The setup script creates `.venv-ai4be/` and installs the package in editable mode and checks the pinned dependencies.

```bash
bash scripts/setup.sh
source .venv-ai4be/bin/activate
python -m unittest discover -s tests -v
ai4be run --quick
```

Quick results go to `runs/smoke/`. Add `--stage hyperparameter-tuning --target EUI --model LR --output runs/smoke-eui-lr` for a smaller check. Use `PYTHON_BIN=/path/to/python3.12 bash scripts/setup.sh` to select another Python 3.12 executable.

## Run in Colab

The [Colab notebook](notebooks/ai4be-colab-drive.ipynb) checks out a GitHub revision and saves checkpoints, CSV files and figures to `MyDrive/AI4BE/runs/`.

## Run the experiments

- **Group 12** is assigned GA, PSO, `swarm_based.COA.OriginalCOA`, `evolutionary_based.EP.OriginalEP` and `bio_based.BSOA.OriginalBSOA`. Part 1 also compares Optuna.
- MEALPY 3.0.2 does not provide the assigned BSOA class. The full run requires that class by default. The short run uses Brain Storm Optimization (`mealpy.human_based.BSO.OriginalBSO`) to check the workflow and records the class. Use `--bsoa-implementation brain-storm` in a full run only if the instructor confirms that implementation.
- Confirm the OE period. The source workbook labels OE in kBtu. The assignment requests kBtu/year. The `raw` mode preserves source values. Choose `annualized` if the source values are confirmed to be lifetime totals, which the code divides by the recorded lifespan.

```bash
ai4be run --iterations 1000 --oe-unit raw
```

The full run uses `runs/grouped/`. To continue an interrupted run, repeat the same command with `--resume`. The checkpoint requires unchanged training code, inputs, package versions and experiment settings. Use `--output runs/<run-name>` for a different run. For OE–GA only, use `ai4be run --stage feature-selection --target OE --optimizer GA --output runs/oe-ga`.

## Build the submission

Use the local `config/submission-members.csv` file. If needed, copy `config/submission-members.example.csv` and enter each member’s student number and name. This file stays outside Git.

```bash
ai4be plot
ai4be package
```

The graph command writes PNG and SVG files to the selected run’s `figures/` folder. CSV names identify tuning metrics, tuning convergence, test predictions, feature selection metrics and feature selection convergence. The submission command takes one complete 1,000-iteration run and writes the Word report and student-number ZIP under `submission/`.

## Project layout

| Path | Contents |
| --- | --- |
| `src/modeling/` | Data preparation, regression models and metrics |
| `src/experiments/` | Optimization, experiment orchestration and checkpoints |
| `src/reporting/` | Figures and submission packaging |
| `data/source/` | EUI and OE ARFFs and the source spreadsheet |
| `docs/` | Architecture and local assignment PDF |
| `notebooks/` | Colab workflow |
| `tests/` | Regression checks |
| `runs/`, `archive/legacy/` | Grouped runs and earlier row-based outputs |

The initial setup targets a local coursework repository. Origin configuration and publishing are separate operations.
