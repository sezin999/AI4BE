"""Run both assignment experiments using one data split and model evaluator."""
import json

import numpy as np

from ..config import METHODS, MODELS, RF_SELECTOR, SEED, TARGETS, TUNERS
from ..modeling.models import evaluate
from .search import feature_selection, hyperparameters

BASELINE = {
    "LR": {"alpha": 1., "fit_intercept": True},
    "M5P": {"max_depth": 8, "min_samples_leaf": 2},
    "RF": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 1, "max_features": .8},
}


def expected_keys():
    return {f"hyperparameter_tuning/{target}/{model}/{method}" for target in TARGETS for model in MODELS
            for method in ("Baseline", *TUNERS)} | {
        f"feature_selection/{target}/{method}" for target in TARGETS for method in METHODS}


def _metadata(settings, optimizer):
    row = {"run_iterations": settings["iterations"], "population_size": settings["population"],
           "cv_folds": settings["folds"], "seed": SEED, "group_number": settings["group_number"]}
    if optimizer != "Baseline":
        row["optimizer_class"] = settings["optimizer_classes"][optimizer]
        row["assigned_optimizer"] = settings["assigned_optimizers"].get(optimizer)
    return row


def _cost(search):
    return {"objective_calls": search.evaluations, "unique_cv_evaluations": search.unique_evaluations,
            "search_seconds": search.seconds}


def tuning_unit(data, model, method, settings):
    params = BASELINE[model]
    search = None
    if method != "Baseline":
        search = hyperparameters(data, model, method, settings["iterations"], settings["population"],
                                  settings["bsoa_implementation"])
        params = search.choice
    metrics, predictions = evaluate(model, params, data, list(data.inputs.columns))
    key = {"target": data.target, "model": model, "optimizer": method, **_metadata(settings, method)}
    if search and not np.isclose(search.score, metrics["cv_mean_r2"], rtol=1e-8, atol=1e-10):
        raise RuntimeError(f"CV score mismatch for {data.target} {model} {method}")

    unit = {
        "hyperparameter_tuning_metrics": [{**key, **metrics, "best_cv_r2": metrics["cv_mean_r2"],
                           "best_params": json.dumps(params),
                           **(_cost(search) if search else {})}],
        "test_predictions": [{**key, **row} for row in predictions],
    }
    if search:
        unit["hyperparameter_tuning_convergence"] = [
            {**key, "iteration": i, "best_cv_r2": point["score"], "parameters": json.dumps(point["choice"])}
            for i, point in enumerate(search.history, 1)
        ]
    return unit


def selection_unit(data, method, settings):
    search = feature_selection(data, method, settings["iterations"], settings["population"],
                               settings["bsoa_implementation"])
    chosen = list(search.choice)
    all_columns = list(data.inputs.columns)
    key = {"target": data.target, "optimizer": method, **_metadata(settings, method)}
    metrics, _ = evaluate("RF", RF_SELECTOR, data, chosen)
    fitness = .9 * (1 - metrics["cv_mean_r2"]) + .1 * len(chosen) / len(all_columns)
    if not np.isclose(search.score, fitness, rtol=1e-8, atol=1e-10):
        raise RuntimeError(f"Fitness mismatch for {data.target} {method}")
    rows = [{**key, "evaluation_model": "RF", "feature_set": "selector",
             "selected_features": json.dumps(chosen), "n_features": len(chosen),
             "model_params": json.dumps(RF_SELECTOR), "fitness": fitness, **metrics, **_cost(search)}]
    for model in MODELS:
        for label, columns in (("all", all_columns), ("selected", chosen)):
            scores, _ = evaluate(model, BASELINE[model], data, columns)
            rows.append({**key, "evaluation_model": model, "feature_set": label,
                         "selected_features": json.dumps(columns), "n_features": len(columns),
                         "model_params": json.dumps(BASELINE[model]), **scores})
    return {
        "feature_selection_metrics": rows,
        "feature_selection_convergence": [
            {**key, "iteration": i, "best_fitness": point["score"],
             "selected_features": json.dumps(point["choice"]), "history_status": "verified"}
            for i, point in enumerate(search.history, 1)
        ],
    }


def run_experiments(store, datasets, stage, targets, models, optimizers):
    completed = store.keys()
    for data in datasets:
        if data.target not in targets:
            continue
        if stage in ("hyperparameter-tuning", "all"):
            for model in models:
                for method in ("Baseline", *TUNERS):
                    key = f"hyperparameter_tuning/{data.target}/{model}/{method}"
                    if key not in completed and (method == "Baseline" or method in optimizers):
                        print(key, flush=True)
                        store.write(key, tuning_unit(data, model, method, store.settings))
        if stage in ("feature-selection", "all"):
            for method in METHODS:
                key = f"feature_selection/{data.target}/{method}"
                if key not in completed and method in optimizers:
                    print(key, flush=True)
                    store.write(key, selection_unit(data, method, store.settings))
