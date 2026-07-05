"""Load, clean, and label the raw Google Play Store listing data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

# Valid Installs values: digits with optional thousands commas and an
# optional trailing plus, e.g. "1,000,000+". Anything else is malformed.
_INSTALLS_PATTERN = r"^\d[\d,]*\+?$"


def load_raw() -> pd.DataFrame:
    """Read the raw csv downloaded by scripts/download_data.py."""
    return pd.read_csv(config.RAW_CSV)


def _size_to_mb(size: pd.Series) -> pd.Series:
    """Convert Size strings ('19M', '510k') to megabytes; anything else is NaN."""
    s = size.astype(str).str.strip()
    mb = pd.Series(np.nan, index=size.index, dtype=float)
    is_m = s.str.endswith("M")
    is_k = s.str.endswith("k")
    mb[is_m] = pd.to_numeric(s[is_m].str[:-1], errors="coerce")
    mb[is_k] = pd.to_numeric(s[is_k].str[:-1], errors="coerce") / 1000.0
    return mb


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply every cleaning rule from the runbook and return a tidy frame.

    Drops malformed and duplicate rows, converts Installs, Price, Size,
    Reviews, and Rating to numeric, and parses Last Updated to datetime.
    """
    out = df.copy()

    # Drop the shifted/malformed rows: Installs must look like "1,000+".
    valid = out["Installs"].astype(str).str.fullmatch(_INSTALLS_PATTERN)
    out = out[valid.fillna(False)]
    out["Installs"] = (
        out["Installs"].str.replace(",", "", regex=False).str.rstrip("+").astype(int)
    )

    # Reviews numeric first so duplicate resolution can rank by it.
    out["Reviews"] = pd.to_numeric(out["Reviews"], errors="coerce").fillna(0).astype(int)
    out = out.drop_duplicates()
    out = (
        out.sort_values("Reviews", ascending=False)
        .drop_duplicates(subset="App", keep="first")
        .sort_index()
    )

    out["Price"] = pd.to_numeric(
        out["Price"].astype(str).str.lstrip("$"), errors="coerce"
    ).fillna(0.0)

    out["size_mb"] = _size_to_mb(out["Size"])
    out["size_missing"] = out["size_mb"].isna()
    out["size_mb"] = out["size_mb"].fillna(out["size_mb"].median())

    out["Rating"] = pd.to_numeric(out["Rating"], errors="coerce")
    out["rating_missing"] = out["Rating"].isna()
    out["Rating"] = out["Rating"].fillna(out["Rating"].median())

    out["Last Updated"] = pd.to_datetime(
        out["Last Updated"], format="%B %d, %Y", errors="coerce"
    )
    assert out["Last Updated"].notna().all(), "unparseable Last Updated values remain"
    return out.reset_index(drop=True)


def make_target(df: pd.DataFrame) -> pd.Series:
    """Map cleaned integer installs to the 5 ordinal tiers defined in config."""
    tiers = pd.cut(
        df["Installs"], bins=config.TIER_BINS, labels=False, right=False
    )
    assert tiers.notna().all(), "some install counts fell outside the tier bins"
    assert set(tiers.unique()) == set(range(5)), "not every tier is represented"
    return tiers.astype(int).rename("tier")
