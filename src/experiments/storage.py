"""Resume complete experiment units and publish tabular results."""
from contextlib import closing
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
from tempfile import NamedTemporaryFile

import pandas as pd

from ..config import ASSIGNED_OPTIMIZERS, BSOA_IMPLEMENTATIONS, DATA_SOURCE, GROUP_NUMBER, ROOT, SEED, SOURCE
from ..modeling.data import dataset_summary, split_tables
from .search import optimizer_class_paths


def run_settings(iterations, population, folds, oe_unit, quick, bsoa_implementation):
    modules = [SOURCE / "config.py", *sorted((SOURCE / "modeling").glob("*.py")),
               *sorted((SOURCE / "experiments").glob("*.py"))]
    inputs = [*modules, ROOT / "requirements.txt", DATA_SOURCE / "eui.arff", DATA_SOURCE / "oe.arff"]
    return {
        "iterations": iterations, "population": population, "folds": folds,
        "oe_unit": oe_unit, "quick": quick, "seed": SEED, "python": platform.python_version(),
        "group_number": GROUP_NUMBER, "bsoa_implementation": bsoa_implementation,
        "bsoa_class": BSOA_IMPLEMENTATIONS[bsoa_implementation],
        "assigned_optimizers": ASSIGNED_OPTIMIZERS,
        "optimizer_classes": optimizer_class_paths(bsoa_implementation),
        "packages": {name: version(name) for name in
                     ("numpy", "pandas", "scikit-learn", "scipy", "mealpy", "optuna", "m5py")},
        "source_sha256": {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                          for path in inputs},
    }


class RunStore:
    def __init__(self, directory: Path, settings=None, resume=False):
        self.directory = directory
        self.path = directory / "run.sqlite"
        if (settings is None or resume) and not self.path.is_file():
            raise FileNotFoundError(f"No experiment database in {directory}")
        directory.mkdir(parents=True, exist_ok=True)
        if settings is not None and not resume:
            if any(directory.iterdir()):
                raise ValueError(f"{directory} is not empty. Use a new --output, or --resume for a grouped run.")
            self.path.touch(exist_ok=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            if settings is not None:
                db.execute("CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, content TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS units (key TEXT PRIMARY KEY, content TEXT NOT NULL)")
                db.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (json.dumps(settings),))
            self.settings = json.loads(db.execute("SELECT content FROM settings WHERE id=1").fetchone()[0])
            if settings is not None and self.settings != settings:
                raise ValueError("Saved run has different code, data, settings or versions. Pick a new --output.")

    def read(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT content FROM units WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def write(self, key, unit):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO units VALUES (?, ?)",
                       (key, json.dumps(unit, allow_nan=False)))

    def keys(self):
        with closing(sqlite3.connect(self.path)) as db:
            return {row[0] for row in db.execute("SELECT key FROM units")}

    def export(self, datasets):
        tables = {}
        with closing(sqlite3.connect(self.path)) as db:
            for _, content in db.execute("SELECT key, content FROM units ORDER BY key"):
                for file, rows in json.loads(content).items():
                    tables.setdefault(file, []).extend(rows)
        assignments, summary = split_tables(datasets)
        frames = {file: pd.DataFrame(rows) for file, rows in tables.items()}
        frames.update({"data_split_assignments": assignments, "data_split_summary": summary,
                       "dataset_summary": dataset_summary(datasets)})
        for file, frame in frames.items():
            self._write_atomic(f"{file}.csv", frame.to_csv(index=False))
        self._write_atomic("run_settings.json", json.dumps(self.settings, indent=2) + "\n")
        return frames

    def _write_atomic(self, file, content):
        with NamedTemporaryFile(dir=self.directory, mode="w", encoding="utf-8", delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(self.directory / file)
