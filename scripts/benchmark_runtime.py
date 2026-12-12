"""Measure a short local AI4BE run and estimate the full search time."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from ai4be.config import FULL_ITERATIONS, METHODS, MODELS, ROOT, RUNS, TARGETS, TUNERS


def search_seconds(file, key_fields, expected):
    scores = {}
    with file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            value = row.get("search_seconds")
            if not value:
                continue
            key = tuple(row[field] for field in key_fields)
            seconds = float(value)
            if key in scores or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Invalid search time for {'/'.join(key)} in {file.name}")
            scores[key] = seconds
    if scores.keys() != expected:
        raise ValueError(f"{file.name} does not contain all expected searches")
    return sum(scores.values())


def estimate(output, iterations, elapsed=None):
    settings = json.loads((output / "run_settings.json").read_text(encoding="utf-8"))
    if settings["iterations"] != iterations or settings["quick"]:
        raise ValueError("The result directory does not match the requested benchmark iterations.")
    tuning = search_seconds(
        output / "hyperparameter_tuning_metrics.csv", ("target", "model", "optimizer"),
        {(target, model, method) for target in TARGETS for model in MODELS for method in TUNERS},
    )
    selection = search_seconds(
        output / "feature_selection_metrics.csv", ("target", "optimizer"),
        {(target, method) for target in TARGETS for method in METHODS},
    )
    scale = FULL_ITERATIONS / iterations
    result = {
        "benchmark_iterations": iterations,
        "target_iterations": FULL_ITERATIONS,
        "scale_factor": scale,
        "observed_hyperparameter_search_seconds": tuning,
        "observed_feature_selection_seconds": selection,
        "linear_search_estimate_hours": (tuning + selection) * scale / 3600,
        "bsoa_class": settings["bsoa_class"],
    }
    if elapsed is not None:
        result["elapsed_seconds_this_invocation"] = elapsed
    (output / "runtime_estimate.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--oe-unit", choices=("raw", "annualized"), default="raw")
    parser.add_argument("--resume", action="store_true", help="Resume a previous benchmark.")
    parser.add_argument("--estimate-only", action="store_true", help="Read completed results without training.")
    args = parser.parse_args()
    if not 2 <= args.iterations < FULL_ITERATIONS:
        parser.error(f"Use between 2 and {FULL_ITERATIONS - 1} benchmark iterations.")
    output = (args.output or RUNS / f"benchmark-{args.iterations}").resolve()

    elapsed = None
    try:
        if not args.estimate_only:
            command = [sys.executable, "-m", "ai4be", "run", "--iterations", str(args.iterations),
                       "--oe-unit", args.oe_unit, "--bsoa-implementation", "brain-storm",
                       "--output", str(output)]
            if args.resume:
                command.append("--resume")
            start = perf_counter()
            subprocess.run(command, cwd=ROOT, check=True)
            elapsed = perf_counter() - start
        result = estimate(output, args.iterations, elapsed)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, "The benchmark did not complete.\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")

    if elapsed is not None:
        print(f"Elapsed this invocation: {elapsed / 60:.1f} min")
    print(f"Linear search estimate for {FULL_ITERATIONS} iterations: "
          f"{result['linear_search_estimate_hours']:.2f} h")
    print(f"Benchmark BSOA implementation: {result['bsoa_class']}")
    print(f"Estimate: {output / 'runtime_estimate.json'}")


if __name__ == "__main__":
    main()
