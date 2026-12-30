import numpy as np
import pandas as pd
import pytest

from src.data import TARGET, city_coordinates, clean, daily_market_index, load
from src.model import RateModel, quarter_end_ramp


@pytest.fixture(scope="module")
def frames():
    train, validation = load("train_test.csv"), load("validation.csv")
    market, coords = daily_market_index(train, validation), city_coordinates(train, validation)
    return clean(train, market, coords), clean(validation, market, coords)


@pytest.fixture(scope="module")
def model(frames):
    recent = frames[0][frames[0]["date"] >= "2025-08-01"]
    return RateModel().fit(recent, recent[TARGET])


def test_cleaning_keeps_rows_and_fixes_values(frames):
    train, validation = frames
    assert (len(train), len(validation)) == (48_000, 12_000)
    assert (train["weight"].dropna() > 0).all()
    assert validation["market_index"].notna().all()


def test_ramp_peaks_on_last_day_and_resets():
    dates = pd.Series(pd.to_datetime(["2025-11-30", "2025-12-01", "2025-12-31", "2026-01-01"]))
    assert quarter_end_ramp(dates) == pytest.approx([0, 0, 1, 0])


def test_quote_signal_cannot_affect_predictions(frames, model):
    sample = frames[1].head(500)
    scrambled = sample.assign(quote_signal=99.0)
    np.testing.assert_array_equal(model.predict(sample), model.predict(scrambled))


def test_unseen_cities_missing_weight_and_row_order(frames, model):
    train, validation = frames
    unseen = validation[~validation["pickup"].isin(train["pickup"])]
    assert unseen["pickup"].nunique() == 8
    predicted = model.predict(unseen)
    assert np.isfinite(predicted).all() and (predicted > 0).all()
    assert np.isfinite(model.predict(validation[validation["weight"].isna()])).all()
    np.testing.assert_allclose(model.predict(unseen.iloc[::-1]), predicted[::-1])


def test_corrupt_labels_do_not_move_the_fit(frames):
    sample = frames[0].tail(8_000)
    rate = sample[TARGET].copy()
    hit = np.random.default_rng(0).choice(len(rate), 100, replace=False)
    rate.iloc[hit] *= 4
    before = RateModel().fit(sample, sample[TARGET]).predict(sample)
    after = RateModel().fit(sample, rate).predict(sample)
    assert np.median(np.abs(after / before - 1)) < 0.003
