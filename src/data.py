"""Reproducible data loading utilities for the Boston Housing dataset.

Loads the classic 506-row housing dataset from OpenML (replacing the removed
`sklearn.datasets.load_boston` API), converts categorical indicators to numeric
types, caches a local CSV copy for offline reproducibility, and supports
excluding the ethically problematic `B` feature from modeling.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "boston_housing.csv"
TARGET_COL = "MEDV"
ETHICALLY_EXCLUDED_COLS = ["B"]

FEATURE_DESCRIPTIONS = {
    "CRIM": "Per-capita crime rate by town",
    "ZN": "Share of residential land zoned for large lots (>25,000 sq ft)",
    "INDUS": "Share of non-retail business acres per town",
    "CHAS": "Charles River adjacency dummy (1 = bounds river, 0 = otherwise)",
    "NOX": "Nitric oxides concentration (parts per 10 million)",
    "RM": "Average number of rooms per dwelling",
    "AGE": "Share of owner-occupied units built prior to 1940",
    "DIS": "Weighted distances to five Boston employment centers",
    "RAD": "Index of accessibility to radial highways",
    "TAX": "Full-value property tax rate per $10,000",
    "PTRATIO": "Pupil-teacher ratio by town",
    "B": "Racial demographic proxy 1000(Bk - 0.63)^2 (excluded from modeling)",
    "LSTAT": "Percentage of lower-status population",
    "MEDV": "Median value of owner-occupied homes in $1,000s (target)",
}


def load_boston_raw(cache_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw 506x14 Boston Housing DataFrame, caching locally as CSV.

    Parameters
    ----------
    cache_path : Path
        Local CSV path used to cache and reload the dataset deterministically.
    """
    if cache_path.exists():
        df = pd.read_csv(cache_path)
    else:
        bunch = fetch_openml(name="boston", version=1, as_frame=True, parser="auto")
        # Convert OpenML categorical columns (CHAS, RAD) to numeric float64.
        df = bunch.frame.apply(pd.to_numeric)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)

    df = df.apply(pd.to_numeric).astype("float64")
    assert df.shape == (506, 14), f"Expected shape (506, 14), got {df.shape}"
    assert int(df.isna().sum().sum()) == 0, "Unexpected missing values in dataset"
    return df


def load_boston_modeling(drop_ethical_b: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X and target series y for modeling.

    Parameters
    ----------
    drop_ethical_b : bool
        If True, drops columns listed in ETHICALLY_EXCLUDED_COLS before returning X.
    """
    df = load_boston_raw()
    drop_cols = [TARGET_COL] + (ETHICALLY_EXCLUDED_COLS if drop_ethical_b else [])
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL].copy()
    return X, y
