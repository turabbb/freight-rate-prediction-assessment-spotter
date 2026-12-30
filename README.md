# Freight Rate Prediction Challenge

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and market index.
Trained on Jan-Oct 2025 and applied to 12,000 loads in Nov-Dec 2025.

**Result:** 1.30% MAPE on a forward holdout (train to August, predict September-October), scored on loads with
valid labels. See [`reports/report.pdf`](reports/report.pdf) for the validation approach and findings.

## Run it

Needs Python 3.9 or newer. From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python -m src.predict     # train, then write validation_predictions.csv and fill the December inputs (seconds)
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

To reproduce the validation results and the report:

```bash
python -m src.validate    # model comparison, ablations, unseen-city test (about a minute)
python -m src.eda         # data-quality checks and figures
python -m src.report      # reports/report.pdf
python -m pytest -q
```

## Layout

| Path | Purpose |
|---|---|
| `src/data.py` | Loading and cleaning |
| `src/model.py` | The model: one ridge regression on log(rate) with a penalty per block |
| `src/validate.py` | Forward-in-time folds, baselines, ablations, unseen-city test |
| `src/predict.py` | Final fit and output files |
| `src/eda.py`, `src/report.py` | Figures and PDF report |
| `score.py` | Provided by Spotter, unchanged |
| `validation_predictions.csv` | Final predictions |

## Key decisions

- **Split by time, not at random.** The task is to forecast the two months after training ends.
- **`quote_signal` is not used.** It mirrors the target, flips sign between months and is unrelated to rates in Nov-Dec.
- **Corrupt rates (1.4%) are ignored in training**; negative weights are treated as sign errors.
- **Unseen cities are priced from their coordinates**, using a smooth map of location effects.
