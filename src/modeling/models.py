"""Regression estimators, fold-local preprocessing and common metrics."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..config import SEED


class M5PRegressor(RegressorMixin, BaseEstimator):
    """Array-safe sklearn wrapper around m5py's M5Prime implementation."""
    def __init__(self, max_depth=8, min_samples_leaf=2):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        from m5py import M5Prime

        self.model_ = M5Prime(max_depth=int(self.max_depth),
                              min_samples_leaf=int(self.min_samples_leaf),
                              use_pruning=True, use_smoothing=True,
                              smoothing_constant=5, random_state=SEED)
        self.model_.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))


def regression_metrics(actual, predicted, prefix):
    """Return the four regression metrics with a clear dataset prefix."""
    return {
        f"{prefix}_r2": r2_score(actual, predicted),
        f"{prefix}_mae": mean_absolute_error(actual, predicted),
        f"{prefix}_rmse": mean_squared_error(actual, predicted) ** 0.5,
        f"{prefix}_mape": mean_absolute_percentage_error(actual, predicted) * 100,
    }


def make_pipeline(model: str, params: dict, X: pd.DataFrame) -> Pipeline:
    # The supplied ARFF files contain no missing values, so imputation is not needed.
    # Categorical columns are one-hot encoded; numeric columns are standardised.
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    prep = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ("numeric", StandardScaler(), numeric_cols),
    ])
    if model == "LR":
        estimator = Ridge(alpha=float(params.get("alpha", 1.0)), fit_intercept=bool(params.get("fit_intercept", True)))
    elif model == "M5P":
        estimator = M5PRegressor(max_depth=int(params.get("max_depth", 8)),
                                 min_samples_leaf=int(params.get("min_samples_leaf", 2)))
    else:
        estimator = RandomForestRegressor(n_estimators=int(params.get("n_estimators", 200)),
                                          max_depth=None if int(params.get("max_depth", 20)) == 0 else int(params.get("max_depth", 20)),
                                          min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                                          max_features=float(params.get("max_features", .8)),
                                          random_state=SEED, n_jobs=1)
    return Pipeline([("preprocess", prep), ("model", estimator)])




def score_cv(model, params, X, y, folds):
    pipe = make_pipeline(model, params, X)
    return float(cross_val_score(pipe, X, y, cv=folds, scoring="r2", error_score="raise").mean())


def evaluate(model, params, data, columns):
    X, y = data.rows("training")
    X_validation, y_validation = data.rows("validation")
    X_test, y_test = data.rows("test")
    X, X_validation, X_test = X[columns], X_validation[columns], X_test[columns]
    pipe = make_pipeline(model, params, X)
    oof = cross_val_predict(pipe, X, y, cv=data.folds)
    cv_scores = [r2_score(y.iloc[held_out], oof[held_out]) for _, held_out in data.folds]
    validation = pipe.fit(X, y).predict(X_validation)
    predictions = pipe.fit(pd.concat([X, X_validation]), pd.concat([y, y_validation])).predict(X_test)
    metrics = {
        "cv_mean_r2": float(np.mean(cv_scores)),
        "cv_oof_r2": float(r2_score(y, oof)),
        "cv_mae": mean_absolute_error(y, oof),
        "cv_rmse": mean_squared_error(y, oof) ** .5,
        "cv_mape": mean_absolute_percentage_error(y, oof) * 100,
        **regression_metrics(y_validation, validation, "validation"),
        **regression_metrics(y_test, predictions, "test"),
    }
    rows = [{"source_row": int(i), "actual": float(a), "predicted": float(p),
             "residual": float(a - p)} for i, a, p in zip(y_test.index, y_test, predictions)]
    return metrics, rows
