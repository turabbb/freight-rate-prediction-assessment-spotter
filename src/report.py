"""Build reports/report.pdf from the saved metrics and figures.

Run: python -m src.report     (after src.validate, src.predict, score.py and src.eda)
"""
from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data import ROOT

WIDTH = A4[0] - 4 * cm
styles = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=6)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
HEAD = ParagraphStyle("head", parent=styles["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)


def figure(path, width=WIDTH):
    w, h = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * h / w)


def table(rows, widths):
    body = [[Paragraph(f"<b>{c}</b>" if i == 0 else str(c), CELL) for c in row] for i, row in enumerate(rows)]
    out = Table(body, colWidths=[w * WIDTH for w in widths], repeatRows=1)
    out.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#666666")),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#d8d8d8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return out


def main() -> None:
    scores = pd.read_json(ROOT / "reports" / "metrics.json")
    holdout = "Sep-Oct (holdout)"
    models = scores[scores["task"] == "model"].pivot(index="name", columns="fold", values="mape_clean")
    held = scores[scores["fold"] == holdout].set_index(["task", "name"])
    final = held.loc[("model", "Structured (final)")]
    unseen = held.loc["unseen"]
    unseen_mape = (unseen["mape_clean"] * unseen["n"]).sum() / unseen["n"].sum()
    expected = 0.88 * final["mape_clean"] + 0.12 * unseen_mape

    folds = ["random 80/20", "May-Jun", "Jun-Jul", "Jul-Aug", holdout]
    order = ["Median $/mile by equipment", "CatBoost + quote_signal", "CatBoost",
             "Structured + CatBoost residual", "Structured (final)"]
    fmt = lambda v: "-" if pd.isna(v) else f"{v:.2f}"
    P = lambda text: Paragraph(text, BODY)
    H = lambda text: Paragraph(text, HEAD)
    fig = ROOT / "reports" / "figures"

    story = [
        Paragraph("Freight rate prediction: validation report", styles["Title"]),
        P(f"The final model predicts September-October rates with a <b>{final['mape_clean']:.2f}% mean absolute "
          f"percentage error</b> (MAE ${final['mae_clean']:.0f}) when trained only on data up to 31 August. "
          f"For cities it has never seen, the error is {unseen_mape:.2f}%. Both figures exclude the 1.4% of loads "
          f"whose recorded rate is corrupt; including them, MAPE is {final['mape_all']:.2f}% and RMSE rises from "
          f"${final['rmse_clean']:.0f} to ${final['rmse_all']:.0f}."),
        H("1. How the data was split"),
        P("The labelled data covers 1 January to 31 October 2025. The loads to predict all fall in November and "
          "December. The real task is therefore forecasting up to two months ahead, and validation copies that: "
          "train on everything up to a cut-off date, then predict the next two months."),
        table([
            ["Fold", "Train", "Predict", "Use"],
            ["1", "Jan - Apr", "May - Jun", "Model settings"],
            ["2", "Jan - May", "Jun - Jul", "Model settings"],
            ["3", "Jan - Jun", "Jul - Aug", "Model settings"],
            ["Holdout", "Jan - Aug", "Sep - Oct", "Final comparison; not used for settings"],
        ], [0.14, 0.2, 0.2, 0.46]),
        Spacer(1, 6),
        P("Two extra checks match the prediction set more closely. First, 12.1% of validation loads touch one of 8 "
          "cities that never appear in training, so all 64 known cities were hidden in 8 groups and scored as "
          "unseen. Second, a random 80/20 split was run only to show how misleading it is."),
        P("<b>Limitation:</b> exploratory analysis looked at all ten labelled months, so the choice of features "
          "(such as the quarter-end effect) was informed by September and October. The holdout is clean for "
          "fitted parameters and settings, but not fully blind."),
        H("2. Why not a random split: the quote_signal trap"),
        P("<b>quote_signal</b> is almost a copy of the rate per mile, but its direction flips from month to month. "
          "In a random split, a model sees every month and learns each month's direction, so its score looks "
          "excellent. In November and December the column has no relationship with the rate. This can be seen "
          "without labels: rate per mile falls strongly with distance, yet quote_signal is uncorrelated with "
          "distance there. The column was removed."),
        figure(fig / "quote_signal.png", WIDTH * 0.92),
        KeepTogether([H("3. Results"), figure(fig / "model_comparison.png", WIDTH * 0.92), Spacer(1, 4),
        P("MAPE (%) on clean labels. All fitted models use the same outlier removal and are scored on the same rows."),
        table([["Model", "Random", *folds[1:4], "Sep-Oct holdout"]]
              + [[m, *[fmt(models.loc[m, f]) for f in folds]] for m in order],
              [0.36, 0.12, 0.12, 0.12, 0.12, 0.16])]),
        Spacer(1, 6),
        P(f"Weighting known and unseen cities as they occur in validation.csv suggests an error of about "
          f"<b>{expected:.1f}%</b> on clean November-December loads, provided the market does not shift again."),
        H("4. Data issues and fixes"),
        table([
            ["Issue", "Evidence", "Fix"],
            ["quote_signal leaks the target", "Correlation with $/mile between +1.00 and -0.99 by month; 0 in Nov-Dec", "Dropped"],
            ["Corrupt rates", "677 loads (1.4%) at 0.18x to 5.3x the expected rate, with a clear gap to normal loads", "Ignored in training"],
            ["Negative weights", "292 train and 145 validation rows; their absolute values fit the normal pattern", "Absolute value"],
            ["Missing weight", "300 train and 165 validation rows", "Own coefficient"],
            ["Missing market_index", "374 train and 249 validation rows; absent from the December file", "Median for that day"],
            ["Unseen cities", "8 cities, 12.1% of validation loads", "Priced from coordinates"],
        ], [0.24, 0.5, 0.26]),
        H("5. The model"),
        P("The final model is a ridge regression on log(rate), structured as a mixed-effects model. It adds smooth "
          "curves for distance and weight, equipment, market_index, a time trend with weekly level changes, a "
          "quarter-end climb for each equipment type, a smooth map of location effects, and offsets for each city "
          "and lane. Lanes with few loads are pulled towards zero, and unseen cities use the map alone."),
        figure(fig / "rate_level.png", WIDTH * 0.92),
        P("It was chosen over boosted trees because the forecast lies beyond the training dates. Trees cannot extend "
          "a trend past the data they were trained on, while this model carries the trend and latest level forward. "
          "Adding CatBoost to its residuals did not help, which suggests little structure is left. The effect of "
          "removing each part, on the holdout:"),
        table([["Version", "MAPE %", "Bias %"]] + [
            [n, f"{held.loc[('ablation', n), 'mape_clean']:.2f}", f"{held.loc[('ablation', n), 'bias_clean']:+.2f}"]
            for n in ["Full model", "No weekly level steps", "No lane offsets", "No quarter-end ramp", "No outlier removal"]
        ], [0.5, 0.25, 0.25]),
        KeepTogether([
            H("6. December prediction chart"),
            P("Produced by the provided score.py for Lexington to Fort Wayne, 360 miles, dry van, 32,000 lb."),
            figure(ROOT / "scorer_results" / "candidate_december.png"),
            P("Only the date changes, so the shape comes from two things. The weekly wave follows market_index, taken "
              "as each day's median across the December loads in validation.csv. The climb through the month is the "
              "quarter-end effect seen in March, June and September."),
            P("<b>Main risk:</b> this assumes December behaves like the other three quarter ends. The training data "
              "has no December, so any Christmas-specific effect cannot be learned or tested."),
        ]),
    ]
    SimpleDocTemplate(
        str(ROOT / "reports" / "report.pdf"), pagesize=A4, title="Freight rate prediction: validation report",
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
    ).build(story)
    print("Wrote reports/report.pdf")


if __name__ == "__main__":
    main()
