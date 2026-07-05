"""Feature engineering: pure transforms from the cleaned frame to model inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the engineered feature frame from a cleaned frame.

    Pure listing-derived transforms only; the target is never used. If a
    'tier' column is present it is carried through for get_xy.
    """
    feat = pd.DataFrame(index=df.index)
    feat["price_log"] = np.log1p(df["Price"])
    feat["is_paid"] = (df["Type"] == "Paid").astype(int)
    feat["size_mb"] = df["size_mb"]
    feat["size_missing"] = df["size_missing"].astype(int)
    feat["rating"] = df["Rating"]
    feat["rating_missing"] = df["rating_missing"].astype(int)
    feat["days_since_update"] = (df["Last Updated"].max() - df["Last Updated"]).dt.days
    feat["update_year"] = df["Last Updated"].dt.year
    feat["update_month"] = df["Last Updated"].dt.month
    feat["name_length"] = df["App"].str.len()
    feat["name_has_number"] = df["App"].str.contains(r"\d", regex=True).astype(int)
    for col in config.CATEGORICAL_FEATURES:
        feat[col] = df[col].astype("category")
    feat["reviews_log"] = np.log1p(df["Reviews"])
    if "tier" in df.columns:
        feat["tier"] = df["tier"]
    return feat


def get_xy(feat: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for feature set 'launch_time' or 'with_engagement'."""
    sets = {
        "launch_time": config.LAUNCH_TIME_FEATURES,
        "with_engagement": config.ENGAGEMENT_FEATURES,
    }
    if feature_set not in sets:
        raise ValueError(f"unknown feature set: {feature_set!r}")
    assert "tier" in feat.columns, "feature frame has no 'tier' column"
    return feat[sets[feature_set]].copy(), feat["tier"].copy()
