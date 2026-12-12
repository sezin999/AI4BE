"""Build the Word experiment report and student-number submission ZIP."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from ..config import DATA_SOURCE, FULL_ITERATIONS, MODELS, ROOT, SOURCE, TARGETS
from ..modeling.data import load_dataset, split_tables
from ..experiments.runner import expected_keys
from .figures import best_by_cv, generate_figures, units
from ..experiments.storage import RunStore, run_settings


def _table(doc, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
    for row in rows:
        for cell, value in zip(table.add_row().cells, row):
            cell.text = str(value)


def _metrics(row, prefix):
    return tuple(f"{float(getattr(row, f'{prefix}_{metric}')):,.4g}"
                 for metric in ("r2", "mae", "rmse", "mape"))


def _build_report(path, store, tables, assignments, figures, members):
    from docx import Document
    from docx.shared import Inches, Pt

    doc = Document()
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption"):
        doc.styles[name].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(1)
        section.left_margin = section.right_margin = Inches(1)

    doc.add_heading("AI4BE Building Energy Prediction", 0)
    doc.add_paragraph("AI for Built Environments, CSE443 / CE471, Assignment 1")
    doc.add_paragraph(f"Group {store.settings['group_number']}")
    for number, name in members:
        doc.add_paragraph(f"{name}, {number}")
    metrics = tables["hyperparameter_tuning_metrics"]
    selection = tables["feature_selection_metrics"]
    doc.add_heading("1. Introduction and objectives", 1)
    doc.add_paragraph("Predict EUI and OE separately using Ridge linear regression (LR), an M5 Prime "
                      "model tree (M5P) and Random Forest (RF). Compare default settings, tuned "
                      "hyperparameters and subsets of the building attributes.")
    doc.add_heading("2. Data and preprocessing", 1)
    doc.add_paragraph("Source: BIM-Based Dataset for Machine Learning Energy Prediction, "
                      "https://zenodo.org/records/17417880. Each ARFF contains 210 rows. "
                      "Both targets and the constant building lifespan are excluded from features. "
                      "Categorical attributes are one-hot encoded and numeric attributes standardized "
                      "within each training fold. The same complete 12-feature profile never crosses partitions.")
    oe_unit = store.settings["oe_unit"]
    if oe_unit == "raw":
        doc.add_paragraph("The OE source column is labelled kBtu and is evaluated on its original scale. "
                          "The assignment specifies kBtu/year. The source period is unresolved, so "
                          "the OE MAE and RMSE below use raw kBtu.")
    else:
        doc.add_paragraph("The OE ARFF values were treated as lifetime kBtu and divided by the "
                          "recorded building lifespan to obtain kBtu/year.")
    _table(doc, ("Target", "Partition", "Rows", "Profiles"),
           ((x.target, x.split, x.rows, x.profiles) for x in assignments.itertuples()))
    summary = tables["dataset_summary"]
    for target in TARGETS:
        doc.add_heading(f"{target} descriptive statistics", 2)
        rows = summary.loc[(summary.target_task == target) & (summary.dtype == "numeric")]
        _table(doc, ("Column", "Mean", "SD", "Min", "Max"),
               ((x.column, *(f"{n:,.4g}" for n in (x.mean, x.std, x.min, x.max)))
                for x in rows.itertuples()))
        categories = summary.loc[(summary.target_task == target) & (summary.dtype == "categorical")]
        for row in categories.itertuples():
            labels = ", ".join(f"{name} ({count})" for name, count in json.loads(row.categories).items())
            doc.add_paragraph(f"{row.column} — {labels}")

    doc.add_heading("3. Baseline models", 1)
    for target in TARGETS:
        doc.add_heading(f"{target} baseline test results ({units(target, oe_unit)})", 2)
        rows = metrics.loc[(metrics.target == target) & (metrics.optimizer == "Baseline")]
        _table(doc, ("Model", "CV R²", "Test R²", "MAE", "RMSE", "MAPE %"),
               ((x.model, f"{x.cv_mean_r2:.5f}", *_metrics(x, "test")) for x in rows.itertuples()))

    doc.add_heading("4. Hyperparameter optimization", 1)
    settings = store.settings
    doc.add_paragraph(f"Search maximizes mean R² on {settings['folds']} group-disjoint training folds "
                      f"with seed {settings['seed']}. Each metaheuristic uses {settings['iterations']} epochs "
                      f"and population {settings['population']}. Optuna uses {settings['iterations']} trials. "
                      "Each table separates mean-fold R² from pooled out-of-fold error metrics.")
    doc.add_paragraph("LR searches a log-scale Ridge alpha (10⁻⁴–10⁴) and intercept. M5P searches "
                      "depth (2–30) and minimum leaf size (1–12). RF searches 10–200 trees, "
                      "depth 2–30, minimum leaf size 1–10 and feature fraction 0.3–1.0. "
                      "The RF tree range includes the 200-tree baseline.")
    tuned = metrics.loc[metrics.optimizer != "Baseline"]
    for (target, model), rows in tuned.groupby(["target", "model"]):
        doc.add_heading(f"{target} / {model}", 2)
        _table(doc, ("Method", "Mean CV R²", "CV MAE", "CV RMSE", "Best parameters"),
               ((x.optimizer, f"{x.cv_mean_r2:.5f}", f"{x.cv_mae:,.4g}", f"{x.cv_rmse:,.4g}",
                 ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in json.loads(x.best_params).items())) for x in rows.itertuples()))
        _table(doc, ("Method", "Test R²", "MAE", "RMSE", "MAPE %"),
               ((x.optimizer, *_metrics(x, "test")) for x in rows.itertuples()))
        doc.add_picture(str(figures / f"hyperparameter_tuning_convergence_{target.lower()}_{model.lower()}.png"), width=Inches(6.3))

    doc.add_heading("5. Feature selection", 1)
    doc.add_paragraph("RF with 25 trees scores each candidate subset. Fitness minimizes "
                      "0.9 × (1 − mean CV R²) + 0.1 × (selected count / 12). Final "
                      "all-versus-selected comparisons use the same baseline configuration per model, "
                      "including 200 trees for RF.")
    for target in TARGETS:
        doc.add_heading(target, 2)
        rows = selection.loc[selection.target == target]
        selectors = rows.loc[rows.feature_set == "selector"]
        _table(doc, ("Method", "Count", "Mean CV R²", "CV MAE", "CV RMSE", "Fitness"),
               ((x.optimizer, x.n_features, f"{x.cv_mean_r2:.5f}", f"{x.cv_mae:,.4g}",
                 f"{x.cv_rmse:,.4g}", f"{x.fitness:.5f}") for x in selectors.itertuples()))
        for row in selectors.itertuples():
            doc.add_paragraph(f"{row.optimizer} — {', '.join(json.loads(row.selected_features))}.")
        doc.add_picture(str(figures / f"feature_selection_convergence_{target.lower()}.png"), width=Inches(6.3))
        _table(doc, ("Method", "Model", "Inputs", "Test R²", "MAE", "RMSE", "MAPE %"),
               ((x.optimizer, x.evaluation_model, x.feature_set, *_metrics(x, "test"))
                for x in rows.loc[rows.feature_set != "selector"].itertuples()))

    doc.add_heading("6. Metaheuristic comparison", 1)
    _table(doc, ("Method", "Group assignment", "Implemented class"),
           [(method, assigned, settings["optimizer_classes"][method])
            for method, assigned in settings["assigned_optimizers"].items()])
    for target in TARGETS:
        rows = tuned.loc[tuned.target == target].groupby("optimizer")
        doc.add_heading(target, 2)
        _table(doc, ("Method", "Mean CV R²", "Calls", "Unique CV evaluations", "Search seconds"),
               ((method, f"{r.cv_mean_r2.mean():.5f}", int(r.objective_calls.sum()),
                 int(r.unique_cv_evaluations.sum()), f"{r.search_seconds.sum():.1f}") for method, r in rows))
    doc.add_paragraph("The table averages CV R² across the three models for each target. "
                      "Calls, unique evaluations and search seconds are totals. Equal epoch and "
                      "trial counts can have different computational costs.")

    doc.add_heading("7. Results and residuals", 1)
    improvements = []
    for target in TARGETS:
        doc.add_heading(f"{target} ({units(target, oe_unit)})", 2)
        for model in MODELS:
            group = metrics.loc[(metrics.target == target) & (metrics.model == model)]
            baseline = group.loc[group.optimizer == "Baseline"].iloc[0]
            winner = best_by_cv(group).iloc[0]
            delta = winner.test_r2 - baseline.test_r2
            improvements.append(delta > 0)
            predictions = tables["test_predictions"]
            rows = predictions.loc[(predictions.target == target) & (predictions.model == model)
                                   & (predictions.optimizer == winner.optimizer)]
            mean_error = float(rows.residual.mean())
            direction = "underprediction" if mean_error >= 0 else "overprediction"
            worst = rows.loc[rows.residual.abs().idxmax()]
            doc.add_paragraph(f"{model}: {winner.optimizer} selected by CV (method name breaks equal scores). "
                              f"Test R² changed by {delta:+.5f} relative to baseline. "
                              f"Mean residual {mean_error:,.4g} indicates average {direction}. "
                              f"The largest absolute residual was {abs(worst.residual):,.4g} "
                              f"at an actual value of {worst.actual:,.4g}.")
            doc.add_picture(str(figures / f"test_diagnostics_{target.lower()}_{model.lower()}.png"), width=Inches(6.3))

    doc.add_heading("8. Conclusion", 1)
    doc.add_paragraph(f"CV-selected tuning improved held-out R² in {sum(improvements)} of "
                      f"{len(improvements)} target–model combinations. These results describe "
                      "the fixed held-out profiles from the supplied simulation dataset. "
                      "The archived CSVs include validation and test metrics, grouped fold assignments "
                      "and a record of the experiment settings.")
    doc.save(path)


def read_members(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["student_number", "name"]:
            raise ValueError("Members CSV must have student_number,name as its first line.")
        members = [((row["student_number"] or "").strip(), (row["name"] or "").strip())
                   for row in reader]
    if not members or any(not number.isascii() or not number.isdecimal() or not name
                          for number, name in members):
        raise ValueError("Enter the numeric student number and name of each group member.")
    if len({number for number, _ in members}) != len(members):
        raise ValueError("Student numbers must be unique.")
    return members


def build_submission(results: Path, output: Path, members_file: Path) -> Path:
    store = RunStore(results)
    if store.settings["quick"] or store.settings["iterations"] != FULL_ITERATIONS:
        raise ValueError(f"Submission requires a complete {FULL_ITERATIONS}-iteration run.")
    missing = expected_keys() - store.keys()
    if missing:
        raise ValueError(f"Run is missing {len(missing)} experiment units. Example: {min(missing)}")
    settings = store.settings
    current = run_settings(settings["iterations"], settings["population"], settings["folds"],
                           settings["oe_unit"], settings["quick"], settings["bsoa_implementation"])
    if current != settings:
        raise ValueError("Current experiment code, data or versions differ from the saved run.")
    datasets = [load_dataset(target, settings["folds"], settings["oe_unit"]) for target in TARGETS]
    members = read_members(members_file)
    tables = store.export(datasets)

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        figures = stage / "figures"
        generate_figures(results, figures)
        _, assignments = split_tables(datasets)
        report = stage / "AI4BE_Assignment_1.docx"
        _build_report(report, store, tables, assignments, figures, members)
        archive = stage / ("_".join(number for number, _ in members) + ".zip")
        files = [ROOT / name for name in ("pyproject.toml", "requirements.txt", "README.md", "README.tr.md",
                                         "CHANGELOG.md", "VERSION", "scripts/setup.sh",
                                         "scripts/benchmark_runtime.py",
                                         "config/submission-members.example.csv")]
        files += [DATA_SOURCE / name for name in ("eui.arff", "oe.arff",
                                                   "BIM-Based Dataset for ML Energy Prediction.xlsx")]
        files += sorted((ROOT / "docs").glob("*.md"))
        files += sorted(SOURCE.rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
            package.write(report, report.name)
            for path in files:
                package.write(path, path.relative_to(ROOT))
            exports = [results / f"{name}.csv" for name in sorted(tables)]
            for path in [*exports, results / "run_settings.json"]:
                package.write(path, f"runs/grouped/{path.name}")
        report.replace(output / report.name)
        archive.replace(output / archive.name)
    return output / archive.name
