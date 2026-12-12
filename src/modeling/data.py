"""Load ARFF inputs and assign whole input profiles to each partition."""
from dataclasses import dataclass
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ..config import DATA_SOURCE, SEED, TARGETS


def read_arff(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the simple nominal/numeric ARFF format supplied by Zenodo."""
    names, nominal = [], {}
    rows, in_data = [], False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@attribute"):
            rest = line[len("@attribute"):].strip()
            name, spec = rest.split(None, 1)
            names.append(name.strip("\"'"))
            spec = spec.strip()
            if spec.startswith("{"):
                nominal[name.strip("\"'")] = [v.strip() for v in spec[1:-1].split(",")]
        elif low.startswith("@data"):
            in_data = True
        elif in_data:
            # Zenodo exports ARFF rows as tab-delimited although ARFF commonly
            # uses commas; accept either representation.
            cells = line.split(",") if "," in line else re.split(r"\s+", line)
            rows.append([x.strip().strip("\"'") for x in cells])
    df = pd.DataFrame(rows, columns=names)
    for col in names:
        if col in nominal:
            df[col] = pd.Categorical(df[col], categories=nominal[col])
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    target = names[-1]
    return df, target


def dataset_summary(datasets):
    rows = []
    for dataset in datasets:
        target, df = dataset.target, dataset.frame
        target_col = TARGETS[target]
        for column in df.columns:
            s = df[column]
            row = {"target_task": target, "column": column,
                   "role": "target" if column == target_col else
                          "excluded_constant" if column == "building_lifespan" else "input",
                   "dtype": "categorical" if isinstance(s.dtype, pd.CategoricalDtype) else "numeric",
                   "rows": len(s), "missing": int(s.isna().sum()), "unique": int(s.nunique())}
            if pd.api.types.is_numeric_dtype(s):
                row.update({"mean": s.mean(), "std": s.std(), "min": s.min(), "max": s.max()})
            else:
                row.update({"mean": None, "std": None, "min": None, "max": None,
                            "categories": json.dumps(s.value_counts(dropna=False).to_dict(), ensure_ascii=False)})
            rows.append(row)
    return pd.DataFrame(rows)




@dataclass
class Dataset:
    target: str
    frame: pd.DataFrame
    inputs: pd.DataFrame
    values: pd.Series
    groups: np.ndarray
    partitions: dict[str, np.ndarray]
    folds: list[tuple[np.ndarray, np.ndarray]]

    def rows(self, partition):
        indices = self.partitions[partition]
        return self.inputs.iloc[indices], self.values.iloc[indices]


def load_dataset(target: str, fold_count: int, oe_unit: str) -> Dataset:
    frame, declared_target = read_arff(DATA_SOURCE / f"{target.lower()}.arff")
    if declared_target != TARGETS[target] or "building_lifespan" not in frame:
        raise ValueError(f"Unexpected schema in {target} ARFF")
    if frame.isna().any().any() or frame["building_lifespan"].nunique() != 1:
        raise ValueError(f"Missing data or nonconstant lifespan in {target} ARFF")
    inputs = frame.drop(columns=[*TARGETS.values(), "building_lifespan"], errors="ignore")
    if len(inputs.columns) != 12 or not np.isfinite(frame.select_dtypes("number").to_numpy()).all():
        raise ValueError(f"Expected 12 finite input features in {target} ARFF")
    if target == "OE" and oe_unit == "annualized":
        if (frame["building_lifespan"] <= 0).any():
            raise ValueError("Annualization requires a positive lifespan")
        frame[declared_target] = frame[declared_target] / frame["building_lifespan"]
    values = frame[declared_target]
    if (values == 0).any():
        raise ValueError(f"{target} contains a zero target value. Review MAPE before training.")

    groups = frame.groupby(list(inputs.columns), sort=True, observed=True).ngroup().to_numpy()
    fit, test = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED)
                     .split(inputs, groups=groups))
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=.15 / .85, random_state=SEED + 1)
                             .split(inputs.iloc[fit], groups=groups[fit]))
    partitions = {"training": fit[train], "validation": fit[validation], "test": test}
    seen = set()
    for indices in partitions.values():
        profiles = set(groups[indices])
        if seen & profiles:
            raise RuntimeError("Input profiles overlap between partitions")
        seen.update(profiles)

    train = partitions["training"]
    cv = list(GroupKFold(n_splits=fold_count).split(inputs.iloc[train], groups=groups[train]))
    for fit_rows, validation_rows in cv:
        if set(groups[train[fit_rows]]) & set(groups[train[validation_rows]]):
            raise RuntimeError("Input profiles overlap within a CV split")
    return Dataset(target, frame, inputs, values, groups, partitions, cv)


def split_tables(datasets):
    assignments, summary = [], []
    for data in datasets:
        cv_by_row = {int(data.partitions["training"][row]): number
                     for number, (_, held_out) in enumerate(data.folds, 1) for row in held_out}
        for split, indices in data.partitions.items():
            summary.append({"target": data.target, "split": split, "rows": len(indices),
                            "profiles": len(set(data.groups[indices]))})
            assignments.extend({"target": data.target, "source_row": int(row),
                                "profile": int(data.groups[row]), "split": split,
                                "cv_fold": cv_by_row.get(int(row), "")} for row in indices)
    return pd.DataFrame(assignments), pd.DataFrame(summary)
