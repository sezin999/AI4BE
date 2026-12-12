"""Protect the grouped split, seeded GA and checkpoint integrity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ai4be.modeling.data import load_dataset
from ai4be.experiments.search import CopyingSingleGA, feature_selection
from ai4be.experiments.storage import RunStore


class ProjectRegressions(unittest.TestCase):
    def test_profiles_never_cross_holdout_or_cv_folds(self):
        for target in ("EUI", "OE"):
            dataset = load_dataset(target, 3, "raw")
            train, validation, test = (set(dataset.groups[dataset.partitions[name]])
                                       for name in ("training", "validation", "test"))
            self.assertEqual(len(train | validation | test), 111)
            self.assertFalse(train & validation or train & test or validation & test)
            train_groups = dataset.groups[dataset.partitions["training"]]
            for fit, held_out in dataset.folds:
                self.assertFalse(set(train_groups[fit]) & set(train_groups[held_out]))

    def test_ga_selection_detaches_parent_arrays(self):
        from types import SimpleNamespace
        ga = CopyingSingleGA(epoch=1, pop_size=10, selection="tournament")
        ga.pop = [SimpleNamespace(solution=np.array([.9, .1])),
                  SimpleNamespace(solution=np.array([.1, .9]))]
        ga.get_index_kway_tournament_selection = lambda *args, **kwargs: (0, 1)
        first, second = ga.selection_process__([])
        first[:] = second[:]
        np.testing.assert_array_equal(ga.pop[0].solution, [.9, .1])

    def test_oe_ga_search_repeats_choice_and_history(self):
        dataset = load_dataset("OE", 3, "raw")
        first = feature_selection(dataset, "GA", 2, 10)
        second = feature_selection(dataset, "GA", 2, 10)
        self.assertEqual(first.choice, second.choice)
        self.assertEqual(first.history, second.history)
        self.assertEqual(first.score, first.history[-1]["score"])

    def test_resume_checks_settings_and_retains_complete_units(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            store = RunStore(path, {"folds": 3})
            store.write("hyperparameter_tuning/EUI/LR/GA", {"metrics": [{"r2": .5}], "curve": [{"value": .5}]})
            resumed = RunStore(path, {"folds": 3}, resume=True)
            self.assertIn("curve", resumed.read("hyperparameter_tuning/EUI/LR/GA"))
            with self.assertRaises(ValueError):
                RunStore(path, {"folds": 5}, resume=True)
