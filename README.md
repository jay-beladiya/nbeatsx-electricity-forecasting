# Electricity Demand Forecasting with NBEATSx

End-to-end 7-day electricity demand forecasting pipeline using the NBEATSx model on the PJM AEP hourly energy dataset.

## Dataset

PJM Hourly Energy Consumption — AEP region (~121k rows, 2004–2018).
Download from Kaggle: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption
Place `AEP_hourly.csv` in the `data/` folder.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook main.ipynb
```

Then: **Kernel → Restart & Run All**

## Project Structure

```
├── main.ipynb          # End-to-end narrative notebook (7 sections)
├── src/
│   ├── preprocess.py   # Data pipeline: load, clean, resample, feature engineer, split, scale
│   ├── model.py        # NBEATSx: build, train, predict, save/load
│   └── evaluate.py     # Metrics (MAE, RMSE, MAPE, sMAPE, Accuracy) and 7 plots
├── data/               # Raw dataset — place AEP_hourly.csv here
├── outputs/
│   ├── forecasts/      # test_forecast.csv, future_forecast.csv
│   └── plots/          # 7 PNG figures saved automatically
└── requirements.txt
```

## Model

**NBEATSx** (Neural Basis Expansion Analysis with Exogenous Variables) via [Nixtla's neuralforecast](https://github.com/Nixtla/neuralforecast).

Key configuration:
- Forecast horizon: 7 days
- Input size: 28 days (4× horizon)
- Exogenous features: day of week, month, is_weekend
- Early stopping patience: 50 steps

## Evaluation

The model is evaluated on a held-out 7-day test set with five metrics and seven visualizations:

| Metric   | Description |
|----------|-------------|
| MAE      | Mean Absolute Error (MW) |
| RMSE     | Root Mean Squared Error |
| MAPE     | Mean Absolute Percentage Error |
| sMAPE    | Symmetric MAPE |
| Accuracy | 100 − MAPE (forecast accuracy %) |

**Plots generated:**
1. EDA overview (full series, monthly, daily patterns)
2. Seasonal decomposition
3. Train / Validation / Test split
4. Forecast vs Actual
5. Residuals over time
6. Error distribution
7. 7-day future forecast

## Results

Held-out 7-day test set, from the executed `main.ipynb` (Section 6):

| Metric   | Value |
|----------|-------|
| MAE      | 1,595.86 MW |
| RMSE     | 1,654.18 MW |
| MAPE     | 10.29% |
| sMAPE    | 9.76% |
| Accuracy | 89.71% |

## Tests

```bash
pytest tests/ -v
```
