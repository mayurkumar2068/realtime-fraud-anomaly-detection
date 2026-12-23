"""Data loading, auditing, chronological splitting, and leakage-safe scaling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

RANDOM_STATE: int = 42
TIME_COLUMN: str = "Time"
TARGET_COLUMN: str = "Class"
AMOUNT_COLUMN: str = "Amount"
V_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS: list[str] = V_COLUMNS + [AMOUNT_COLUMN]
EXPECTED_COLUMNS: list[str] = [TIME_COLUMN] + V_COLUMNS + [AMOUNT_COLUMN, TARGET_COLUMN]


@dataclass(frozen=True)
class TimeSplit:
    """Chronological train/validation/test split and metadata."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    duplicates_removed: int
    duplicate_class_counts: dict[int, int]
    raw_shape: tuple[int, int]
    clean_shape: tuple[int, int]

    def summary(self) -> pd.DataFrame:
        """Return a summary table with counts, fraud rates, and time spans."""
        rows: list[dict[str, Any]] = []
        for name, df in [("train", self.train), ("val", self.val), ("test", self.test)]:
            t_min = float(df[TIME_COLUMN].min())
            t_max = float(df[TIME_COLUMN].max())
            span_s = t_max - t_min
            n_total = len(df)
            n_fraud = int((df[TARGET_COLUMN] == 1).sum())
            n_normal = n_total - n_fraud
            rows.append(
                {
                    "split": name,
                    "rows": n_total,
                    "share_pct": round(100.0 * n_total / len(self.clean_data), 2),
                    "normal": n_normal,
                    "fraud": n_fraud,
                    "fraud_rate_pct": round(100.0 * n_fraud / n_total, 4),
                    "time_start_s": t_min,
                    "time_end_s": t_max,
                    "time_span_days": round(span_s / 86400.0, 4),
                }
            )
        return pd.DataFrame(rows)

    @property
    def clean_data(self) -> pd.DataFrame:
        """Total cleaned row count helper via concatenated metadata."""
        return pd.concat([self.train, self.val, self.test], axis=0)


@dataclass
class ScaledSplitData:
    """Feature matrices, labels, metadata, and fitted scaler for one setup."""

    X_train_all: np.ndarray
    X_train_normal: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    scaled_columns: list[str]
    scaler_fit_scope: str
    scaler: RobustScaler


def load_raw_data(csv_path: str | Path = "data/creditcard.csv") -> pd.DataFrame:
    """Load the raw ULB/Kaggle credit card dataset and validate its schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path.resolve()}. "
            "Place creditcard.csv inside the data/ directory."
        )

    df = pd.read_csv(path)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def audit_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core data-quality statistics for the raw dataset."""
    class_counts = {int(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()}
    dup_mask = df.duplicated(keep="first")
    dup_df = df.loc[dup_mask]
    dup_class_counts = {
        int(k): int(v) for k, v in dup_df[TARGET_COLUMN].value_counts().sort_index().items()
    }
    time_min = float(df[TIME_COLUMN].min())
    time_max = float(df[TIME_COLUMN].max())
    is_monotonic_time = bool(df[TIME_COLUMN].is_monotonic_increasing)

    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values_total": int(df.isna().sum().sum()),
        "missing_by_column": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "class_counts": class_counts,
        "fraud_rate_pct": float(100.0 * class_counts.get(1, 0) / len(df)),
        "duplicate_rows": int(dup_mask.sum()),
        "duplicate_class_counts": dup_class_counts,
        "time_min_s": time_min,
        "time_max_s": time_max,
        "time_span_days": float((time_max - time_min) / 86400.0),
        "time_is_monotonic": is_monotonic_time,
    }


def remove_duplicates_and_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> TimeSplit:
    """Drop exact duplicates first, sort stably by Time, and split chronologically.

    No random shuffling is ever performed so the model is evaluated strictly on
    future transactions relative to its training period.
    """
    if not (0 < train_frac < 1 and 0 < val_frac < 1 and train_frac + val_frac < 1):
        raise ValueError("train_frac and val_frac must be positive and sum to < 1.")

    raw_shape = df.shape
    dup_mask = df.duplicated(keep="first")
    dup_class_counts = {
        int(k): int(v) for k, v in df.loc[dup_mask, TARGET_COLUMN].value_counts().sort_index().items()
    }
    duplicates_removed = int(dup_mask.sum())

    clean = df.loc[~dup_mask].copy()
    clean = clean.sort_values(by=TIME_COLUMN, kind="mergesort").reset_index(drop=True)

    n = len(clean)
    train_end = int(np.floor(n * train_frac))
    val_end = int(np.floor(n * (train_frac + val_frac)))

    train_df = clean.iloc[:train_end].copy().reset_index(drop=True)
    val_df = clean.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = clean.iloc[val_end:].copy().reset_index(drop=True)

    return TimeSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        duplicates_removed=duplicates_removed,
        duplicate_class_counts=dup_class_counts,
        raw_shape=raw_shape,
        clean_shape=clean.shape,
    )


def scale_split_features(
    split: TimeSplit,
    scale_v_features: bool = False,
    fit_on_normal_only: bool = True,
) -> ScaledSplitData:
    """Build feature arrays (excluding raw Time) and fit RobustScaler on train only.

    Args:
        split: Chronological TimeSplit produced by `remove_duplicates_and_split`.
        scale_v_features: If False, scale only `Amount` and keep `V1`-`V28` as-is.
            If True, scale `V1`-`V28` and `Amount` together.
        fit_on_normal_only: If True, fit the scaler using only normal (`Class == 0`)
            training rows to match semi-supervised novelty detection strictly.
            If False, fit on all training rows without using labels.
    """
    scaled_columns = FEATURE_COLUMNS.copy() if scale_v_features else [AMOUNT_COLUMN]
    scaler_fit_scope = "train_normal" if fit_on_normal_only else "train_all_unlabeled"

    train_features = split.train[FEATURE_COLUMNS].copy()
    val_features = split.val[FEATURE_COLUMNS].copy()
    test_features = split.test[FEATURE_COLUMNS].copy()

    y_train = split.train[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_val = split.val[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_test = split.test[TARGET_COLUMN].to_numpy(dtype=np.int64)

    fit_mask = (y_train == 0) if fit_on_normal_only else np.ones(len(y_train), dtype=bool)
    scaler = RobustScaler()
    scaler.fit(train_features.loc[fit_mask, scaled_columns].to_numpy(dtype=np.float64))

    train_features.loc[:, scaled_columns] = scaler.transform(
        train_features[scaled_columns].to_numpy(dtype=np.float64)
    )
    val_features.loc[:, scaled_columns] = scaler.transform(
        val_features[scaled_columns].to_numpy(dtype=np.float64)
    )
    test_features.loc[:, scaled_columns] = scaler.transform(
        test_features[scaled_columns].to_numpy(dtype=np.float64)
    )

    X_train_all = train_features.to_numpy(dtype=np.float64)
    X_train_normal = X_train_all[y_train == 0]
    X_val = val_features.to_numpy(dtype=np.float64)
    X_test = test_features.to_numpy(dtype=np.float64)

    return ScaledSplitData(
        X_train_all=X_train_all,
        X_train_normal=X_train_normal,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=FEATURE_COLUMNS.copy(),
        scaled_columns=scaled_columns,
        scaler_fit_scope=scaler_fit_scope,
        scaler=scaler,
    )


def get_time_span_days(df: pd.DataFrame) -> float:
    """Return the elapsed time span of a split in days."""
    return float((df[TIME_COLUMN].max() - df[TIME_COLUMN].min()) / 86400.0)


def transform_transactions(
    rows: list[dict[str, float]],
    scaler: RobustScaler,
    feature_names: list[str],
    scale_v_features: bool = False,
) -> np.ndarray:
    """Order transaction dicts into a 2D array matching training and apply RobustScaler.

    Shared by the FastAPI service and tests so inference preprocessing never diverges
    from training preprocessing.
    """
    if not rows:
        raise ValueError("rows must be non-empty.")

    df = pd.DataFrame(rows)
    missing = [col for col in feature_names if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    ordered = df[list(feature_names)].astype(np.float64).copy()
    scaled_cols = list(feature_names) if scale_v_features else [AMOUNT_COLUMN]
    ordered.loc[:, scaled_cols] = scaler.transform(
        ordered[scaled_cols].to_numpy(dtype=np.float64)
    )
    return ordered.to_numpy(dtype=np.float64)


def check_boundary_ties(split: TimeSplit) -> dict[str, int]:
    """Count rows sharing the exact timestamp at the train/val and val/test cutoffs."""
    train_end_time = split.train[TIME_COLUMN].iloc[-1]
    val_start_time = split.val[TIME_COLUMN].iloc[0]
    val_end_time = split.val[TIME_COLUMN].iloc[-1]
    test_start_time = split.test[TIME_COLUMN].iloc[0]

    train_val_overlap = (
        int((split.train[TIME_COLUMN] == train_end_time).sum() + (split.val[TIME_COLUMN] == train_end_time).sum())
        if train_end_time == val_start_time
        else 0
    )
    val_test_overlap = (
        int((split.val[TIME_COLUMN] == val_end_time).sum() + (split.test[TIME_COLUMN] == val_end_time).sum())
        if val_end_time == test_start_time
        else 0
    )
    return {
        "train_end_time_s": int(train_end_time),
        "val_start_time_s": int(val_start_time),
        "train_val_tie_rows": train_val_overlap,
        "val_end_time_s": int(val_end_time),
        "test_start_time_s": int(test_start_time),
        "val_test_tie_rows": val_test_overlap,
    }
