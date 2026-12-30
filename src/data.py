"""Loading and cleaning. Every cleaning rule here is backed by a check in src/eda.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Columns the model may use. `quote_signal` is deliberately absent: it is a disguised copy of
# the target whose sign flips between months and which carries no information in Nov-Dec.
TARGET = "posted_rate"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Median market_index per calendar day, used wherever a load has no value of its own."""
    both = pd.concat([f[["date", "market_index"]] for f in frames])
    return both.groupby("date")["market_index"].median()


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, as supplied in the data."""
    parts = [
        f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for f in frames
        for side in ("pickup", "delivery")
    ]
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def clean(frame: pd.DataFrame, market_by_day: pd.Series, coords: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy. Rows are never dropped here, so predictions stay 1:1 with inputs."""
    out = frame.copy()
    # Negative weights are sign errors: |weight| follows the same rate curve as valid rows.
    out["weight"] = out["weight"].abs()
    # Missing weights stay NaN; the model gives them their own coefficient.

    if "market_index" not in out:
        out["market_index"] = float("nan")
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_by_day))
    if out["market_index"].isna().any():
        raise ValueError("market_index unavailable for some dates")

    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            out[f"{side}_{axis}"] = out[side].map(coords[axis])
    if out[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("unknown city without coordinates")
    return out
