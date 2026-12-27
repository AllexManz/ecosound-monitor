"""Simple, explainable checks for changes in acoustic activity."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "site", "bird_score"}


def validate_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and sort the uploaded observation history."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Не хватает колонок: {', '.join(sorted(missing))}")
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    result["bird_score"] = pd.to_numeric(result["bird_score"], errors="coerce")
    result = result.dropna(subset=["timestamp", "site", "bird_score"])
    if ((result["bird_score"] < 0) | (result["bird_score"] > 1)).any():
        raise ValueError("Значения bird_score должны быть в диапазоне от 0 до 1.")
    return result.sort_values(["site", "timestamp"])


def detect_drops(frame: pd.DataFrame, history_points: int = 4, drop_fraction: float = 0.5) -> pd.DataFrame:
    """Flag a latest observation below a fraction of its prior median."""
    records = []
    for site, group in frame.groupby("site", sort=True):
        values = group.sort_values("timestamp")
        if len(values) <= history_points:
            continue
        baseline = float(values.iloc[-history_points - 1 : -1]["bird_score"].median())
        latest = float(values.iloc[-1]["bird_score"])
        records.append(
            {
                "site": site,
                "timestamp": values.iloc[-1]["timestamp"],
                "bird_score": latest,
                "baseline_median": baseline,
                "alert": baseline > 0 and latest < baseline * drop_fraction,
            }
        )
    return pd.DataFrame(records)
