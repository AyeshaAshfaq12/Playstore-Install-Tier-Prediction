"""Download the Google Play Store listing dataset into data/raw.

Fetches with the standard library only, validates with pandas, and skips
the download when a valid copy is already on disk.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TARGET = PROJECT_ROOT / "data" / "raw" / "googleplaystore.csv"
URL = (
    "https://raw.githubusercontent.com/qiaochen/"
    "DataAnalysis4GooglePlayStore/master/googleplaystore.csv"
)
EXPECTED_COLUMNS = {
    "App", "Category", "Rating", "Reviews", "Size", "Installs", "Type",
    "Price", "Content Rating", "Genres", "Last Updated", "Current Ver",
    "Android Ver",
}
MIN_ROWS = 10_000


def validate(path: Path) -> int:
    """Assert the csv at path has the expected 13 columns and enough rows.

    Returns the row count. Raises AssertionError on a schema mismatch.
    """
    df = pd.read_csv(path)
    assert set(df.columns) == EXPECTED_COLUMNS, f"unexpected columns: {sorted(df.columns)}"
    assert len(df) > MIN_ROWS, f"too few rows: {len(df)}"
    return len(df)


def main() -> None:
    """Download the dataset unless a valid copy already exists, then validate."""
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        try:
            rows = validate(TARGET)
            print(f"{TARGET.name} already present and valid ({rows} rows), skipping download")
            return
        except Exception:
            print(f"{TARGET.name} exists but failed validation, re-downloading")
    urllib.request.urlretrieve(URL, TARGET)
    rows = validate(TARGET)
    print(f"downloaded {TARGET.name}: {rows} rows, schema ok")


if __name__ == "__main__":
    main()
