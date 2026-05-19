import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def load_and_parse(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, parse_dates=["Datetime"])
    df = df.set_index("Datetime").sort_index()
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="first")]
    df = df.asfreq("h")
    df["AEP_MW"] = df["AEP_MW"].ffill(limit=3)
    df["AEP_MW"] = df["AEP_MW"].interpolate(method="time")
    median = df["AEP_MW"].median()
    mad = (df["AEP_MW"] - median).abs().median()
    # Use robust IQR-based bounds; fall back to median+/-3*1.4826*MAD
    q1 = df["AEP_MW"].quantile(0.25)
    q3 = df["AEP_MW"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 3 * iqr
    upper = q3 + 3 * iqr
    df["AEP_MW"] = df["AEP_MW"].clip(lower=lower, upper=upper)
    return df


def resample_daily(df: pd.DataFrame) -> pd.DataFrame:
    return df[["AEP_MW"]].resample("D").mean()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["year"] = df.index.year
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["lag_7"] = df["AEP_MW"].shift(7)
    df["lag_14"] = df["AEP_MW"].shift(14)
    df = df.dropna()
    return df


def split_data(df: pd.DataFrame, val_days: int = 60, test_days: int = 14):
    test = df.iloc[-test_days:]
    val = df.iloc[-val_days:-test_days]
    train = df.iloc[:-val_days]
    return train, val, test


def scale_data(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    scaler = StandardScaler()
    train_scaled = train.copy()
    val_scaled = val.copy()
    test_scaled = test.copy()
    train_scaled["AEP_MW"] = scaler.fit_transform(train[["AEP_MW"]])
    val_scaled["AEP_MW"] = scaler.transform(val[["AEP_MW"]])
    test_scaled["AEP_MW"] = scaler.transform(test[["AEP_MW"]])
    return train_scaled, val_scaled, test_scaled, scaler


def to_neuralforecast_df(df: pd.DataFrame, unique_id: str = "AEP") -> pd.DataFrame:
    nf_df = df.reset_index().rename(columns={"index": "ds", "Datetime": "ds", "AEP_MW": "y"})
    nf_df["unique_id"] = unique_id
    cols = ["unique_id", "ds", "y", "day_of_week", "month", "is_weekend"]
    return nf_df[[c for c in cols if c in nf_df.columns]]
