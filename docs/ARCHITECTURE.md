# AI4BE experiment architecture

**English** · [Türkçe](ARCHITECTURE.tr.md)

| Module | Responsibility |
| --- | --- |
| `src/modeling/data.py`, `src/config.py` | Validate source data, share experiment settings and assign rows to groups |
| `src/modeling/models.py` | Fold-local preprocessing, estimators and regression metrics |
| `src/experiments/search.py` | Seeded optimization, cached objectives and convergence verification |
| `src/experiments/runner.py`, `src/experiments/storage.py` | Experiment orchestration, transactional checkpoints and CSV exports |
| `src/cli.py`, `src/reporting/` | CLI commands, graphs and submission packaging |

Each ARFF has 210 records and 111 distinct profiles over 12 predictor columns. Both targets and constant building lifespan stay outside the predictor set. The same profile is assigned to one partition only. The default split gives 144 training, 33 validation and 33 test rows per target. Training uses the same group-based CV folds for every feature subset. Test metrics use a model refit on training plus validation.

Part 1 searches for maximum mean-fold CV R². All models report mean-fold and combined out-of-fold R², and MAE, RMSE and MAPE. Part 2 selects subsets with a 25-tree RF and a fitness that balances CV R² with the proportion of selected inputs. Baseline all-versus-selected comparisons use equal model settings. The run database commits metrics and histories for each completed unit before the CSV export. Run settings and BSOA result rows record the implementation class selected for Group 12.

The original row-split results are kept under `archive/legacy/`. New experiments use `runs/`. The source is [Zenodo record 17417880](https://zenodo.org/records/17417880). The local assignment PDF is in `docs/assignment/`.
