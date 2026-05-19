import pandas as pd
import numpy as np
import pytest
from src.preprocess import load_and_parse, clean_data, resample_daily, add_features, split_data

def make_raw_df(n=100):
    dates = pd.date_range("2020-01-01", periods=n, freq="h")
    return pd.DataFrame({"Datetime": dates.strftime("%Y-%m-%d %H:%M:%S"), "AEP_MW": np.random.uniform(10000, 20000, n)})

def test_load_and_parse_sets_datetime_index(tmp_path):
    raw = make_raw_df()
    csv_path = tmp_path / "test.csv"
    raw.to_csv(csv_path, index=False)
    df = load_and_parse(str(csv_path))
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert "AEP_MW" in df.columns

def test_clean_data_drops_duplicates():
    dates = pd.date_range("2020-01-01", periods=10, freq="h")
    df = pd.DataFrame({"AEP_MW": np.random.uniform(10000, 20000, 10)}, index=dates)
    df = pd.concat([df, df.iloc[:2]])
    cleaned = clean_data(df)
    assert cleaned.index.duplicated().sum() == 0

def test_clean_data_caps_outliers():
    dates = pd.date_range("2020-01-01", periods=100, freq="h")
    values = np.full(100, 15000.0)
    values[50] = 999999.0
    df = pd.DataFrame({"AEP_MW": values}, index=dates)
    cleaned = clean_data(df)
    mean = np.full(100, 15000.0).mean()
    std = np.full(100, 15000.0).std()
    assert cleaned["AEP_MW"].max() <= mean + 3 * std + 1

def test_resample_daily_produces_daily_index():
    dates = pd.date_range("2020-01-01", periods=48, freq="h")
    df = pd.DataFrame({"AEP_MW": np.random.uniform(10000, 20000, 48)}, index=dates)
    daily = resample_daily(df)
    assert daily.index.freq == "D" or (daily.index[1] - daily.index[0]).days == 1

def test_add_features_adds_expected_columns():
    dates = pd.date_range("2020-01-01", periods=30, freq="D")
    df = pd.DataFrame({"AEP_MW": np.random.uniform(10000, 20000, 30)}, index=dates)
    featured = add_features(df)
    for col in ["day_of_week", "month", "quarter", "year", "is_weekend", "lag_7", "lag_14"]:
        assert col in featured.columns, f"Missing column: {col}"

def test_split_data_returns_correct_sizes():
    dates = pd.date_range("2020-01-01", periods=200, freq="D")
    df = pd.DataFrame({"AEP_MW": np.random.uniform(10000, 20000, 200)}, index=dates)
    train, val, test = split_data(df)
    assert len(test) == 14
    assert len(val) == 46
    assert len(train) == 200 - 60
