"""Train on all labelled data, then fill the validation template and the December inputs.

Run: python -m src.predict
"""
from __future__ import annotations

import pandas as pd

from src.data import DATA, ROOT, TARGET, city_coordinates, clean, daily_market_index, load
from src.model import RateModel


def fit_final() -> tuple[RateModel, pd.Series, pd.DataFrame]:
    train, validation = load("train_test.csv"), load("validation.csv")
    # Feature columns of validation.csv are inputs we are given, so its market_index and city
    # coordinates may be used. It contains no rates.
    market = daily_market_index(train, validation)
    coords = city_coordinates(train, validation)
    frame = clean(train, market, coords)
    return RateModel().fit(frame, frame[TARGET]), market, coords


def main() -> None:
    model, market, coords = fit_final()
    print(f"Trained on {model.inliers_.sum():,} loads; ignored {(~model.inliers_).sum()} corrupt labels.")

    validation = clean(load("validation.csv"), market, coords)
    rates = pd.Series(model.predict(validation), index=validation["load_id"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(rates).round(2)
    template.to_csv(ROOT / "validation_predictions.csv", index=False)

    # Only the date changes in these rows; market_index is that day's median from validation.csv.
    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path)
    december["predicted_rate"] = model.predict(
        clean(load("december_chart_inputs.csv"), market, coords)
    ).round(2)
    december.to_csv(path, index=False)
    print("Wrote validation_predictions.csv and data/december_chart_inputs.csv")


if __name__ == "__main__":
    main()
