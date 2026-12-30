"""Forward-in-time validation: model comparison, ablations and unseen-city test.

Run: python -m src.validate      (writes reports/metrics.json)
"""
from __future__ import annotations

import os

# Several fits run side by side, so keep each one to two threads.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "2")

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from src.data import ROOT, TARGET, city_coordinates, clean, daily_market_index, load
from src.model import RateModel, quarter_end_ramp

# Each fold trains on everything up to `origin` and predicts the next two months, which is
# exactly the job on validation.csv (train to 31 Oct, predict Nov-Dec).
CV_FOLDS = {
    "May-Jun": ("2025-04-30", "2025-06-30"),
    "Jun-Jul": ("2025-05-31", "2025-07-31"),
    "Jul-Aug": ("2025-06-30", "2025-08-31"),
}
HOLDOUT = {"Sep-Oct (holdout)": ("2025-08-31", "2025-10-31")}
FOLDS = {**CV_FOLDS, **HOLDOUT}

CATEGORICAL = ["equipment", "pickup", "delivery"]
NUMERIC = ["distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


@lru_cache(maxsize=1)
def development() -> pd.DataFrame:
    raw = load("train_test.csv")
    frame = clean(raw, daily_market_index(raw), city_coordinates(raw))
    # Corrupt labels are flagged once, with one rule, so all models are scored on the same rows.
    frame["clean_label"] = RateModel().fit(frame, frame[TARGET]).inliers_
    return frame


def split(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = development()
    if name == "random 80/20":
        test = np.random.default_rng(0).random(len(frame)) < 0.2
        return frame[~test], frame[test]
    origin, end = FOLDS[name]
    return frame[frame["date"] <= origin], frame[(frame["date"] > origin) & (frame["date"] <= end)]


def metrics(actual: pd.Series, predicted: np.ndarray, ok: pd.Series) -> dict:
    error = predicted - actual.to_numpy()
    pct = np.abs(error) / actual.to_numpy()
    ok = ok.to_numpy()
    return {
        "mape_clean": 100 * pct[ok].mean(),
        "mae_clean": np.abs(error[ok]).mean(),
        "rmse_clean": float(np.sqrt((error[ok] ** 2).mean())),
        "bias_clean": 100 * (error[ok] / actual.to_numpy()[ok]).mean(),
        "mape_all": 100 * pct.mean(),
        "mae_all": np.abs(error).mean(),
        "rmse_all": float(np.sqrt((error**2).mean())),
    }


# ---- competitors ---------------------------------------------------------
def boosted_features(f: pd.DataFrame, quote_signal: bool) -> pd.DataFrame:
    x = f[CATEGORICAL + NUMERIC].copy()
    x["day"] = (f["date"] - pd.Timestamp("2025-01-01")).dt.days
    x["month"] = f["date"].dt.month
    x["weekday"] = f["date"].dt.dayofweek
    x["ramp"] = quarter_end_ramp(f["date"])
    if quote_signal:
        x["quote_signal"] = f["quote_signal"]
    return x


def boost(train, test, target, quote_signal=False, iterations=1200):
    model = CatBoostRegressor(
        iterations=iterations, learning_rate=0.06, depth=6, cat_features=CATEGORICAL,
        random_seed=0, thread_count=2, verbose=False, allow_writing_files=False,
    )
    model.fit(boosted_features(train, quote_signal), target)
    return model.predict(boosted_features(test, quote_signal))


def predict_with(kind: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    if kind == "Median $/mile by equipment":
        per_mile = (train[TARGET] / train["distance"]).groupby(train["equipment"]).median()
        return (test["equipment"].map(per_mile) * test["distance"]).to_numpy()

    structured = RateModel().fit(train, train[TARGET])
    if kind == "Structured (final)":
        return structured.predict(test)

    # Every boosted model gets the same outlier removal, so the comparison is fair.
    good = train[structured.inliers_]
    if kind == "Structured + CatBoost residual":
        residual = np.log(good[TARGET] / structured.predict(good))
        return structured.predict(test) * np.exp(boost(good, test, residual, iterations=300))
    log_per_mile = np.log(good[TARGET] / good["distance"])
    uses_signal = kind == "CatBoost + quote_signal"
    return test["distance"].to_numpy() * np.exp(boost(good, test, log_per_mile, uses_signal))


ABLATIONS = {
    "Full model": {},
    "No quarter-end ramp": {"use_ramp": False},
    "No weekly level steps": {"penalty_step": 1e8},
    "No lane offsets": {"penalty_lane": 1e8},
    "No outlier removal": {"outlier_cut": np.inf},
}


def run(job: tuple) -> dict:
    task, name, fold = job
    train, test = split(fold)
    if task == "model":
        predicted = predict_with(name, train, test)
    elif task == "ablation":
        predicted = RateModel(**ABLATIONS[name]).fit(train, train[TARGET]).predict(test)
    else:  # hide a group of cities from training, score only the loads that touch them
        cities = np.random.default_rng(1).permutation(sorted(train["pickup"].unique()))
        hidden = set(cities[int(name) :: 8])
        touches = lambda f: f["pickup"].isin(hidden) | f["delivery"].isin(hidden)
        train, test = train[~touches(train)], test[touches(test)]
        predicted = RateModel().fit(train, train[TARGET]).predict(test)
    return {"task": task, "name": name, "fold": fold, "n": len(test),
            **metrics(test[TARGET], predicted, test["clean_label"])}


def main() -> None:
    boosted = ["CatBoost + quote_signal", "CatBoost"]
    models = ["Median $/mile by equipment", *boosted, "Structured + CatBoost residual", "Structured (final)"]
    holdout = next(iter(HOLDOUT))
    jobs = [("model", m, "random 80/20") for m in [*boosted, "Structured (final)"]]
    jobs += [("model", m, fold) for fold in FOLDS for m in models]
    jobs += [("ablation", a, holdout) for a in ABLATIONS]
    jobs += [("unseen", str(i), holdout) for i in range(8)]
    # Slowest first keeps the workers evenly loaded.
    jobs.sort(key=lambda j: "CatBoost" not in j[1])
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = pd.DataFrame(pool.map(run, jobs))

    (ROOT / "reports").mkdir(exist_ok=True)
    results.to_json(ROOT / "reports" / "metrics.json", orient="records", indent=1)
    pd.set_option("display.width", 200)
    table = results[results["task"] == "model"].pivot(index="name", columns="fold", values="mape_clean")
    print("MAPE % on clean labels\n", table[["random 80/20", *FOLDS]].round(2).to_string())
    print(results[results["fold"] == holdout].drop(columns=["fold"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
