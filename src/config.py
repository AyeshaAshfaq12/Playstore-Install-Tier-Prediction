"""Central constants: seed, project paths, tier definition, and feature lists."""
from pathlib import Path

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "googleplaystore.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Ordinal install tiers. Bin edges are lower-inclusive: tier k covers
# [TIER_BINS[k], TIER_BINS[k + 1]).
TIER_BINS = [0, 1_000, 100_000, 1_000_000, 100_000_000, float("inf")]
TIER_LABELS = ["<1K", "1K-100K", "100K-1M", "1M-100M", "100M+"]

# Kept as pandas category dtype; LightGBM and CatBoost consume them natively.
CATEGORICAL_FEATURES = ["Category", "Content Rating", "Genres"]

# The honest cold-start feature set: nothing that accrues after launch
# except the listing itself. Reviews are deliberately excluded.
LAUNCH_TIME_FEATURES = [
    "price_log",
    "is_paid",
    "size_mb",
    "size_missing",
    "rating",
    "rating_missing",
    "days_since_update",
    "update_year",
    "update_month",
    "name_length",
    "name_has_number",
    *CATEGORICAL_FEATURES,
]

# The comparison set: launch-time features plus one engagement signal.
ENGAGEMENT_FEATURES = [*LAUNCH_TIME_FEATURES, "reviews_log"]

# Shared model settings so the notebook and train.py stay identical.
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "class_weight": "balanced",
    "random_state": SEED,
    "verbosity": -1,
}
CATBOOST_PARAMS = {
    "iterations": 400,
    "learning_rate": 0.08,
    "depth": 8,
    "loss_function": "MultiClass",
    "auto_class_weights": "Balanced",
    "cat_features": CATEGORICAL_FEATURES,
    "random_seed": SEED,
    "verbose": 0,
    "allow_writing_files": False,
}
