"""Random Forest price forecaster for single-day and multi-day recursive predictions."""

from dataclasses import dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.data.feature_engineering import NUMERIC_FEATURES, SERIES_COLS
from src.decision.data_loader import DecisionData, get_latest_series_history

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "rf_tuned_model.joblib"
DEFAULT_ENCODER_PATH = BASE_DIR / "data" / "processed_fe" / "encoder.joblib"
FEATURE_COLS = NUMERIC_FEATURES + SERIES_COLS


@dataclass(frozen=True)
class PriceForecaster:
    """Wrapper around the tuned Random Forest model and ordinal encoder."""

    model: object
    encoder: object
    comm_medians: dict[str, float]
    global_median: float


def load_forecaster(
    data: DecisionData,
    model_path: Path | None = None,
    encoder_path: Path | None = None,
) -> PriceForecaster:
    """Load the tuned Random Forest model, encoder, and commodity fallback medians."""
    model = joblib.load(model_path or DEFAULT_MODEL_PATH)
    encoder = joblib.load(encoder_path or DEFAULT_ENCODER_PATH)

    comm_medians = (
        data.prices.groupby("Commodity")["Modal_Price"].median().to_dict()
    )
    global_median = float(data.prices["Modal_Price"].median())

    return PriceForecaster(
        model=model,
        encoder=encoder,
        comm_medians=comm_medians,
        global_median=global_median,
    )


def _build_feature_row(
    forecaster: PriceForecaster,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    grade: str,
    target_date: pd.Timestamp,
    past_dates: list[pd.Timestamp],
    past_prices: list[float],
) -> pd.DataFrame:
    """Build the 17-feature DataFrame row matching feature_engineering.py."""
    fallback = float(
        forecaster.comm_medians.get(commodity, forecaster.global_median)
    )

    n = len(past_prices)
    lag_1 = past_prices[-1] if n >= 1 else fallback
    lag_2 = past_prices[-2] if n >= 2 else fallback
    lag_7 = past_prices[-7] if n >= 7 else fallback

    last_7 = past_prices[-7:]
    last_30 = past_prices[-30:]
    rolling_mean_7 = float(np.mean(last_7)) if n >= 1 else fallback
    rolling_std_7 = float(np.std(last_7, ddof=1)) if n >= 2 else 0.0
    rolling_mean_30 = float(np.mean(last_30)) if n >= 1 else fallback

    days_since_last = (
        float((target_date - past_dates[-1]).days) if past_dates else -1.0
    )

    row = {
        "Year": target_date.year,
        "Month": target_date.month,
        "Day": target_date.day,
        "DayOfWeek": target_date.dayofweek,
        "DayOfYear": target_date.dayofyear,
        "lag_1_price": lag_1,
        "lag_2_price": lag_2,
        "lag_7_price": lag_7,
        "rolling_mean_7": rolling_mean_7,
        "rolling_std_7": rolling_std_7,
        "rolling_mean_30": rolling_mean_30,
        "days_since_last": days_since_last,
        "District": district,
        "Market": market,
        "Commodity": commodity,
        "Variety": variety,
        "Grade": grade,
    }
    df_row = pd.DataFrame([row], columns=FEATURE_COLS)
    df_row[SERIES_COLS] = forecaster.encoder.transform(df_row[SERIES_COLS])
    return df_row


def predict_price(
    forecaster: PriceForecaster,
    data: DecisionData,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    grade: str = "FAQ",
    target_date: str | pd.Timestamp | None = None,
) -> float:
    """Predict Modal_Price for a single target date using prior historical prices."""
    history = get_latest_series_history(
        data, district, market, commodity, variety, grade
    )
    if target_date is None:
        if history.empty:
            ts = data.prices["Arrival_Date"].max() + pd.Timedelta(days=1)
        else:
            ts = history["Arrival_Date"].max() + pd.Timedelta(days=1)
    else:
        ts = pd.Timestamp(target_date)

    prior = history[history["Arrival_Date"] < ts]
    past_dates = list(prior["Arrival_Date"])
    past_prices = [float(p) for p in prior["Modal_Price"]]

    X = _build_feature_row(
        forecaster,
        district,
        market,
        commodity,
        variety,
        grade,
        ts,
        past_dates,
        past_prices,
    )
    return float(forecaster.model.predict(X)[0])


def forecast_horizon(
    forecaster: PriceForecaster,
    data: DecisionData,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    grade: str = "FAQ",
    start_date: str | pd.Timestamp | None = None,
    horizon_days: int = 14,
    current_price: float | None = None,
) -> list[dict]:
    """Recursively forecast prices from day 0 (start_date) through day horizon_days."""
    if horizon_days < 0:
        raise ValueError("horizon_days must be non-negative.")

    history = get_latest_series_history(
        data, district, market, commodity, variety, grade
    )
    if start_date is None:
        if history.empty:
            base_ts = data.prices["Arrival_Date"].max()
        else:
            base_ts = history["Arrival_Date"].max()
    else:
        base_ts = pd.Timestamp(start_date)

    prior = history[history["Arrival_Date"] < base_ts]
    past_dates = list(prior["Arrival_Date"])
    past_prices = [float(p) for p in prior["Modal_Price"]]

    results: list[dict] = []
    for day_offset in range(horizon_days + 1):
        ts = base_ts + pd.Timedelta(days=day_offset)
        if day_offset == 0 and current_price is not None:
            pred = float(current_price)
        else:
            # Check if actual price exists on base_ts (day 0) when current_price isn't passed
            exact = history[history["Arrival_Date"] == ts]
            if day_offset == 0 and not exact.empty:
                pred = float(exact["Modal_Price"].iloc[-1])
            else:
                X = _build_feature_row(
                    forecaster,
                    district,
                    market,
                    commodity,
                    variety,
                    grade,
                    ts,
                    past_dates,
                    past_prices,
                )
                pred = float(forecaster.model.predict(X)[0])

        results.append(
            {
                "day_offset": day_offset,
                "date": ts.strftime("%Y-%m-%d"),
                "predicted_price": round(pred, 2),
            }
        )
        past_dates.append(ts)
        past_prices.append(pred)

    return results
