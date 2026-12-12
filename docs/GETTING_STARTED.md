# AI4BE getting started

**English** · [Türkçe](GETTING_STARTED.tr.md) · [Project home](../README.md)

AI4BE predicts **energy use intensity (EUI)** and **operational energy (OE)** separately from BIM simulations for a CSE443 / CE471 assignment. Run a short trial, check its outputs, then start the full experiment.

## 1. Start locally

1. Download or clone the project. Open a terminal in the project root, where `pyproject.toml` and `README.md` are located.
2. Check that Python 3.12 is available and set up the environment.

   ```bash
   python3.12 --version
   bash scripts/setup.sh
   source .venv-ai4be/bin/activate
   ```

3. Check the command and start the one-iteration trial.

   ```bash
   ai4be --help
   ai4be run --quick
   ai4be plot --results runs/smoke
   ```

The trial produces CSV files under `runs/smoke/` and PNG and SVG figures under `runs/smoke/figures/`. If setup cannot locate Python, supply the executable with `PYTHON_BIN=/full/path/to/python3.12 bash scripts/setup.sh`. Reactivate the environment when opening a new terminal.

## 2. Run in Colab

1. Open the [Colab notebook](../notebooks/ai4be-colab-drive.ipynb). Set `REPO_URL` to the HTTPS address of a GitHub repository containing the current project source and ARFF files. Set `GIT_REF` to the branch, tag or commit.
2. For a private repository, add a read-authorized `GITHUB_TOKEN` to Colab **Secrets**, enable notebook access, and set `PRIVATE_REPO = True`.
3. Use `RUN_MODE = "quick"` for a one-iteration check, `"benchmark"` for a ten-iteration timing estimate, or `"full"` for the entire experiment. Rerun the cells from the top after changing modes.

Outputs go to `MyDrive/AI4BE/runs/<RUN_NAME>-quick/`, `<RUN_NAME>-benchmark-10/`, or `<RUN_NAME>-full/`. The notebook resumes with the same run name, settings and saved commit. After a disconnect, run the cells again from the top. Completed units saved to Drive are reused. An interrupted unit starts over.

## 3. Run the full experiment

To time a local 10-iteration benchmark, run this from the project root:

```bash
.venv-ai4be/bin/python scripts/benchmark_runtime.py
```

The benchmark writes `runs/benchmark-10/runtime_estimate.json`. If interrupted, add `--resume` to the same command. It uses Brain Storm and linearly extrapolates search time. Caching can change the actual full-run duration.

1. Check the [Group 12 algorithm mapping](../README.md#run-the-experiments). The pinned MEALPY version lacks the exact BSOA class in the assignment. Full runs require the assigned class by default. Use the documented Brain Storm option for a full run only if the instructor confirms it.
2. Confirm the OE unit. If the source values have no confirmed annual basis, use `raw` to retain the original values and label their raw unit in the report. If the source values are confirmed to be lifetime totals, choose `annualized` to calculate annual values.
3. Start the full run. It can take several hours depending on the machine and the candidates evaluated by the optimizers.

   ```bash
   ai4be run --iterations 1000 --oe-unit raw
   ```

The default full-run directory is `runs/grouped/`. To resume, add `--resume` to the **same command**. If code, data, Python or dependency versions, or experiment settings change, choose a new directory such as `--output runs/new-run`. Pass the same custom directory as `--results` to the plotting and packaging commands. Use a full run for the submission package.

## 4. Read the outputs

| File or directory | What it shows |
| --- | --- |
| `data_split_assignments.csv` | Each row’s partition, input profile and CV fold where applicable |
| `hyperparameter_tuning_metrics.csv` | Baseline and tuned configurations, CV metrics and test metrics by target and model |
| `feature_selection_metrics.csv` | Selected columns, fitness and comparisons of all versus selected inputs |
| `test_predictions.csv` | Actual values, predictions and residuals on the test set |
| `figures/` | Convergence, actual-versus-predicted and residual plots |

Hyperparameters are selected by **mean CV R²** within the training partition. Read `test_r2`, `test_mae`, `test_rmse` and `test_mape` for performance on held-out data. EUI and OE use different units and scales. Compare error magnitudes within each target. [Experiment architecture](ARCHITECTURE.md)

## 5. Build the submission

1. Copy `config/submission-members.example.csv` to `config/submission-members.csv`. Keep the `student_number,name` header and enter the actual group members in your local file. In Colab, place the membership file at `MyDrive/AI4BE/submission-members.csv`.
2. Run these commands locally. In Colab, use the equivalent plotting and submission cells.

   ```bash
   ai4be plot --results runs/grouped
   ai4be package --results runs/grouped
   ```

3. Open the Word report and student-number ZIP under `submission/`. Check member details and the tables and figures for both EUI and OE. In Colab, the package goes to the `submission/` directory inside the selected Drive run.
