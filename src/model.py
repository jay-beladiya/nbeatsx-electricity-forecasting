import pandas as pd
import pickle
from pathlib import Path
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATSx
from neuralforecast.losses.pytorch import MAE

MODELS_DIR = Path("outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_model(early_stop: bool = True) -> NeuralForecast:
    model = NBEATSx(
        h=7,
        input_size=28,
        stack_types=["identity", "trend", "seasonality"],
        n_blocks=[1, 1, 1],
        mlp_units=[[512, 512], [512, 512], [512, 512]],
        futr_exog_list=["day_of_week", "month", "is_weekend"],
        loss=MAE(),
        max_steps=1000,
        learning_rate=1e-3,
        batch_size=32,
        early_stop_patience_steps=50 if early_stop else -1,
        val_check_steps=50,
    )
    return NeuralForecast(models=[model], freq="D")


def train_model(nf: NeuralForecast, train_df: pd.DataFrame, val_df: pd.DataFrame) -> NeuralForecast:
    full_train = pd.concat([train_df, val_df]).sort_values("ds")
    nf.fit(df=full_train, val_size=len(val_df))
    return nf


def predict(nf: NeuralForecast, futr_df: pd.DataFrame) -> pd.DataFrame:
    return nf.predict(futr_df=futr_df)


def save_model(nf: NeuralForecast, path: str = "outputs/nbeats_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(nf, f)


def load_model(path: str = "outputs/nbeats_model.pkl") -> NeuralForecast:
    with open(path, "rb") as f:
        return pickle.load(f)


def make_future_df(last_date: pd.Timestamp, horizon: int = 7, unique_id: str = "AEP") -> pd.DataFrame:
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    future_df = pd.DataFrame({"ds": future_dates})
    future_df["unique_id"] = unique_id
    future_df["day_of_week"] = future_df["ds"].dt.dayofweek
    future_df["month"] = future_df["ds"].dt.month
    future_df["is_weekend"] = (future_df["ds"].dt.dayofweek >= 5).astype(int)
    return future_df
