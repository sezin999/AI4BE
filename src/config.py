from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
DATA_SOURCE = ROOT / "data" / "source"
RUNS = ROOT / "runs"
TARGETS = {"EUI": "annual_energy_use_intensity", "OE": "operational_energy"}
MODELS = ("LR", "M5P", "RF")
GROUP_NUMBER = 12
ASSIGNED_OPTIMIZERS = {
    "GA": "Genetic Algorithm",
    "PSO": "Particle Swarm Optimization",
    "COA": "swarm_based.COA.OriginalCOA",
    "EP": "evolutionary_based.EP.OriginalEP",
    "BSOA": "bio_based.BSOA.OriginalBSOA",
}
METHODS = tuple(ASSIGNED_OPTIMIZERS)
TUNERS = ("OPTUNA", *METHODS)
BSOA_IMPLEMENTATIONS = {
    "assigned": f"mealpy.{ASSIGNED_OPTIMIZERS['BSOA']}",
    "brain-storm": "mealpy.human_based.BSO.OriginalBSO",
}
SEED = 42
FULL_ITERATIONS = 1000
RF_SELECTOR = {"n_estimators": 25, "max_depth": 20, "min_samples_leaf": 1, "max_features": 0.8}
