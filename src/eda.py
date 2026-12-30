"""Data checks and the figures used in the report.

Run: python -m src.eda      (after src.validate, which writes reports/metrics.json)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT, TARGET, clean, load
from src.model import EPOCH
from src.predict import fit_final

FIGURES = ROOT / "reports" / "figures"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlesize": 10, "savefig.dpi": 200,
})


def print_quality_checks(train, validation) -> None:
    for name, f in (("train", train), ("validation", validation)):
        print(f"{name}: {len(f):,} rows, {f['date'].min():%Y-%m-%d} to {f['date'].max():%Y-%m-%d}, "
              f"duplicate ids {f['load_id'].duplicated().sum()}, "
              f"negative weights {(f['weight'] < 0).sum()}, missing weights {f['weight'].isna().sum()}, "
              f"missing market_index {f['market_index'].isna().sum()}")
    new = sorted(set(validation["pickup"]) - set(train["pickup"]))
    touched = validation["pickup"].isin(new) | validation["delivery"].isin(new)
    print(f"cities only in validation: {new} ({touched.mean():.1%} of loads)")


def quote_signal_figure(train, validation, predicted) -> None:
    per_mile = train[TARGET] / train["distance"]
    good = train["inlier"]
    known = per_mile[good].groupby(train["date"].dt.month).corr(train["quote_signal"])
    future = (predicted / validation["distance"]).groupby(validation["date"].dt.month).corr(validation["quote_signal"])
    print("quote_signal correlation with $/mile:", known.round(3).to_dict(), future.round(3).to_dict())

    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.bar(known.index, known, width=0.5, color=BLUE, label="vs actual rate per mile")
    ax.bar(future.index, future, width=0.5, color=ORANGE, label="vs predicted rate per mile")
    for month, value in pd.concat([known, future]).items():
        ax.annotate(f"{value:.2f}".replace("-0.00", "0.00"), (month, value), ha="center",
                    va="bottom" if value > -0.05 else "top",
                    xytext=(0, 2 if value > -0.05 else -2), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="#c2c2c2", linewidth=1)
    ax.set(xticks=range(1, 13), ylim=(-1.25, 1.25), ylabel="Correlation",
           title="quote_signal flips sign between months and is dead in Nov-Dec")
    ax.set_xticklabels(pd.date_range("2025-01-01", periods=12, freq="MS").strftime("%b"))
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.savefig(FIGURES / "quote_signal.png", bbox_inches="tight")
    plt.close(fig)


def rate_level_figure(model, train, validation, predicted) -> None:
    """Daily rate level once distance, lane, equipment, weight and market_index are removed."""
    def level(f, rate):
        still = model.predict(f.assign(date=EPOCH))
        return 100 * (np.exp(np.log(rate / still).groupby([f["equipment"], f["date"]]).mean()) - 1)

    good = train[train["inlier"]]
    actual, future = level(good, good[TARGET]), level(validation, predicted)
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    for equipment, color in (("Flatbed", ORANGE), ("Dry Van", BLUE)):
        ax.plot(actual[equipment], color=color, linewidth=1.4, label=equipment)
        ax.plot(future[equipment], color=color, linewidth=1.4, linestyle=(0, (3, 1.5)))
    ax.axvline(pd.Timestamp("2025-11-01"), color=MUTED, linewidth=1)
    ax.text(pd.Timestamp("2025-11-03"), ax.get_ylim()[1], "predicted", color=MUTED, fontsize=8, va="top")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set(ylabel="% vs 1 January", title="Rates drift up, step mid-year and climb into each quarter end")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(FIGURES / "rate_level.png", bbox_inches="tight")
    plt.close(fig)


def comparison_figure() -> None:
    scores = pd.read_json(ROOT / "reports" / "metrics.json")
    table = scores[scores["task"] == "model"].pivot(index="name", columns="fold", values="mape_clean")
    order = ["CatBoost + quote_signal", "CatBoost", "Structured (final)"]
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    for offset, fold, color, label in (
        (0.17, "random 80/20", BLUE, "Random 80/20 split"),
        (-0.17, "Sep-Oct (holdout)", ORANGE, "Forward holdout (train to Aug, predict Sep-Oct)"),
    ):
        values = table.loc[order, fold]
        ax.barh(y + offset, values, height=0.3, color=color, label=label)
        for position, value in zip(y + offset, values):
            ax.annotate(f"{value:.2f}%", (value, position), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8)
    ax.set(yticks=y, yticklabels=order, xlabel="MAPE on clean labels (lower is better)",
           title="A random split would have picked the wrong model")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.28), ncol=2)
    fig.savefig(FIGURES / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw_train, raw_validation = load("train_test.csv"), load("validation.csv")
    print_quality_checks(raw_train, raw_validation)
    model, market, coords = fit_final()
    train = clean(raw_train, market, coords).assign(inlier=model.inliers_)
    validation = clean(raw_validation, market, coords)
    ratio = (train[TARGET] / model.predict(train))[~train["inlier"]]
    print(f"corrupt labels: {len(ratio)} ({len(ratio) / len(train):.1%}), actual/expected "
          f"{ratio.min():.2f}x to {ratio.max():.2f}x")
    predicted = pd.Series(model.predict(validation), index=validation.index)
    quote_signal_figure(train, validation, predicted)
    rate_level_figure(model, train, validation, predicted)
    comparison_figure()


if __name__ == "__main__":
    main()
