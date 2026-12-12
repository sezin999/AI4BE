"""Run AI4BE building energy experiments and prepare their results."""
import argparse
from pathlib import Path

from .config import BSOA_IMPLEMENTATIONS, FULL_ITERATIONS, MODELS, ROOT, RUNS, TARGETS, TUNERS


def _run(args):
    from .experiments.runner import run_experiments
    from .experiments.search import resolve_bsoa
    from .experiments.storage import RunStore, run_settings
    from .modeling.data import load_dataset

    iterations = 1 if args.quick else args.iterations
    if iterations < 1 or args.population < 10 or args.folds < 2:
        raise ValueError("Use iterations >= 1, population >= 10, and folds >= 2.")
    if args.stage == "feature-selection" and args.optimizer and "OPTUNA" in args.optimizer:
        raise ValueError("Optuna is available for hyperparameter tuning only.")
    if args.stage == "feature-selection" and args.model:
        raise ValueError("--model filters hyperparameter tuning. Feature selection compares all models.")
    optimizers = args.optimizer or TUNERS
    bsoa = args.bsoa_implementation or ("brain-storm" if args.quick else "assigned")
    if "BSOA" in optimizers:
        resolve_bsoa(bsoa)
        print(f"Group 12 BSOA implementation: {BSOA_IMPLEMENTATIONS[bsoa]}", flush=True)
    output = args.output or RUNS / ("smoke" if args.quick else "grouped")
    datasets = [load_dataset(target, args.folds, args.oe_unit) for target in TARGETS]
    settings = run_settings(iterations, args.population, args.folds, args.oe_unit, args.quick, bsoa)
    store = RunStore(output, settings, args.resume)
    run_experiments(store, datasets, args.stage, args.target or TARGETS,
                    args.model or MODELS, optimizers)
    store.export(datasets)
    print(f"Results: {output.resolve()}")


def _plot(args):
    from .reporting.figures import generate_figures

    paths = generate_figures(args.results, args.output)
    print(f"Generated {len(paths)} PNG and {len(paths)} SVG figures in {paths[0].parent}")


def _package(args):
    from .reporting.submission import build_submission

    print(f"Submission: {build_submission(args.results, args.output, args.members)}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ai4be", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Run tuning, feature selection or both")
    run.add_argument("--stage", choices=("all", "hyperparameter-tuning", "feature-selection"),
                     default="all")
    run.add_argument("--iterations", type=int, default=FULL_ITERATIONS)
    run.add_argument("--population", type=int, default=10)
    run.add_argument("--folds", type=int, default=3)
    run.add_argument("--target", choices=TARGETS, action="append")
    run.add_argument("--model", choices=MODELS, action="append")
    run.add_argument("--optimizer", choices=TUNERS, action="append")
    run.add_argument("--bsoa-implementation", choices=BSOA_IMPLEMENTATIONS,
                     help="Default: assigned for full runs, brain-storm for --quick.")
    run.add_argument("--oe-unit", choices=("raw", "annualized"), default="raw",
                     help="Choose annualized only if OE is confirmed to be lifetime kBtu.")
    run.add_argument("--output", type=Path)
    run.add_argument("--quick", action="store_true", help="Use one iteration and a separate run directory")
    run.add_argument("--resume", action="store_true")
    run.set_defaults(action=_run)

    plot = commands.add_parser("plot", help="Render convergence and diagnostic figures")
    plot.add_argument("--results", type=Path, default=RUNS / "grouped")
    plot.add_argument("--output", type=Path)
    plot.set_defaults(action=_plot)

    package = commands.add_parser("package", help="Build the Word report and submission ZIP")
    package.add_argument("--results", type=Path, default=RUNS / "grouped")
    package.add_argument("--output", type=Path, default=ROOT / "submission")
    package.add_argument("--members", type=Path, default=ROOT / "config" / "submission-members.csv")
    package.set_defaults(action=_package)

    args = parser.parse_args(argv)
    try:
        args.action(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"{error}\n")
