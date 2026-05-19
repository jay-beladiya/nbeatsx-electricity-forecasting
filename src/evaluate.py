import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from pathlib import Path

PLOTS_DIR = Path("outputs/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    smape = np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100
    accuracy = 100 - mape
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "sMAPE": smape, "Accuracy": accuracy}


def plot_eda(df: pd.DataFrame, save: bool = True):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    axes[0].plot(df.index, df["AEP_MW"], linewidth=0.5, color="steelblue")
    axes[0].set_title("Daily Electricity Demand (AEP) — Full Series")
    axes[0].set_ylabel("MW")
    monthly = df["AEP_MW"].groupby(df.index.month).mean()
    axes[1].bar(monthly.index, monthly.values, color="coral")
    axes[1].set_title("Average Demand by Month")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("MW")
    daily = df["AEP_MW"].groupby(df.index.dayofweek).mean()
    axes[2].bar(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], daily.values, color="mediumseagreen")
    axes[2].set_title("Average Demand by Day of Week")
    axes[2].set_ylabel("MW")
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "eda_overview.png", dpi=150)
    plt.close(fig)


def plot_seasonal_decomposition(df: pd.DataFrame, save: bool = True):
    result = seasonal_decompose(df["AEP_MW"], model="additive", period=365)
    fig = result.plot()
    fig.set_size_inches(14, 10)
    plt.suptitle("Seasonal Decomposition (Additive, period=365 days)", y=1.01)
    if save:
        fig.savefig(PLOTS_DIR / "seasonal_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_split(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(train.index, train["AEP_MW"], label="Train", color="steelblue")
    ax.plot(val.index, val["AEP_MW"], label="Validation", color="orange")
    ax.plot(test.index, test["AEP_MW"], label="Test", color="tomato")
    ax.set_title("Train / Validation / Test Split")
    ax.set_ylabel("MW")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "data_split.png", dpi=150)
    plt.close(fig)


def plot_forecast_vs_actual(dates, y_true: np.ndarray, y_pred: np.ndarray, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(dates, y_true, label="Actual", color="steelblue")
    ax.plot(dates, y_pred, label="Forecast", color="tomato", linestyle="--")
    ax.set_title("Forecast vs Actual (Test Set)")
    ax.set_ylabel("MW")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "forecast_vs_actual.png", dpi=150)
    plt.close(fig)


def plot_residuals(dates, y_true: np.ndarray, y_pred: np.ndarray, save: bool = True):
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(dates, residuals, color="purple")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Residuals Over Time")
    ax.set_ylabel("Error (MW)")
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "residuals.png", dpi=150)
    plt.close(fig)


def plot_error_distribution(y_true: np.ndarray, y_pred: np.ndarray, save: bool = True):
    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(residuals, kde=True, ax=ax, color="slateblue")
    ax.axvline(0, color="red", linewidth=1, linestyle="--")
    ax.set_title("Error Distribution")
    ax.set_xlabel("Residual (MW)")
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "error_distribution.png", dpi=150)
    plt.close(fig)


def plot_confidence_intervals(dates, y_pred: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(dates, y_pred, label="Forecast", color="tomato")
    ax.fill_between(dates, y_lo, y_hi, alpha=0.3, color="tomato", label="90% CI")
    ax.set_title("7-Day Forecast with Confidence Intervals")
    ax.set_ylabel("MW")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "confidence_intervals.png", dpi=150)
    plt.close(fig)


def plot_future_forecast(future_dates, y_pred: np.ndarray, historical: pd.DataFrame, save: bool = True):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(historical.index[-60:], historical["AEP_MW"].iloc[-60:], label="Historical (last 60 days)", color="steelblue")
    ax.plot(future_dates, y_pred, label="Future Forecast (7 days)", color="tomato", linestyle="--", marker="o")
    ax.set_title("7-Day Ahead Future Forecast")
    ax.set_ylabel("MW")
    ax.legend()
    plt.tight_layout()
    if save:
        fig.savefig(PLOTS_DIR / "future_forecast.png", dpi=150)
    plt.close(fig)
