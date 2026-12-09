"""Add leak-free lag and rolling price features, split chronologically per district, and encode."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

BASE_DIR = Path(__file__).resolve().parents[2]
INPUT_PATH = BASE_DIR / "data" / "cleaned_agricultural_prices.csv"
OUT_DIR = BASE_DIR / "data" / "processed_fe"

SERIES_COLS = ["District", "Market", "Commodity", "Variety", "Grade"]
NUMERIC_FEATURES = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "DayOfYear",
    "lag_1_price",
    "lag_2_price",
    "lag_7_price",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_30",
    "days_since_last",
]
LAG_PRICE_COLS = [
    "lag_1_price",
    "lag_2_price",
    "lag_7_price",
    "rolling_mean_7",
    "rolling_mean_30",
]
TARGET_COL = "Modal_Price"


def add_lag_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute past-only lag and rolling features per market-commodity-variety-grade series."""
    df = df.copy()
    df["_dt"] = pd.to_datetime(df["Arrival_Date"])
    df = df.sort_values(SERIES_COLS + ["_dt"]).reset_index(drop=True)

    grp = df.groupby(SERIES_COLS, sort=False)
    shifted_price = grp[TARGET_COL].shift(1)

    df["lag_1_price"] = shifted_price
    df["lag_2_price"] = grp[TARGET_COL].shift(2)
    df["lag_7_price"] = grp[TARGET_COL].shift(7)
    df["rolling_mean_7"] = shifted_price.groupby(
        [df[c] for c in SERIES_COLS], sort=False
    ).transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["rolling_std_7"] = shifted_price.groupby(
        [df[c] for c in SERIES_COLS], sort=False
    ).transform(lambda s: s.rolling(7, min_periods=2).std())
    df["rolling_mean_30"] = shifted_price.groupby(
        [df[c] for c in SERIES_COLS], sort=False
    ).transform(lambda s: s.rolling(30, min_periods=1).mean())
    df["days_since_last"] = grp["_dt"].diff().dt.days

    return df.drop(columns=["_dt"])


def per_district_chronological_split(
    df: pd.DataFrame, train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each district chronologically without splitting a single day across train/test."""
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in df.groupby("District", sort=True):
        group = group.sort_values("Arrival_Date").reset_index(drop=True)
        split_idx = int(len(group) * train_frac)
        cutoff_date = group.loc[split_idx, "Arrival_Date"]

        train_parts.append(group[group["Arrival_Date"] < cutoff_date])
        test_parts.append(group[group["Arrival_Date"] >= cutoff_date])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def impute_and_encode(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, OrdinalEncoder]:
    """Impute cold-start NaNs using train medians only and encode categoricals."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    comm_medians = train_df.groupby("Commodity")[TARGET_COL].median()
    global_median = float(train_df[TARGET_COL].median())

    for split_df in (train_df, test_df):
        fallback = split_df["Commodity"].map(comm_medians).fillna(global_median)
        for col in LAG_PRICE_COLS:
            split_df[col] = split_df[col].fillna(fallback)
        split_df["rolling_std_7"] = split_df["rolling_std_7"].fillna(0.0)
        split_df["days_since_last"] = split_df["days_since_last"].fillna(-1.0)

    feature_cols = NUMERIC_FEATURES + SERIES_COLS
    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].copy()
    y_test = test_df[TARGET_COL].copy()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=int,
    )
    X_train[SERIES_COLS] = encoder.fit_transform(X_train[SERIES_COLS])
    X_test[SERIES_COLS] = encoder.transform(X_test[SERIES_COLS])
    return X_train, X_test, y_train, y_test, encoder


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    df_fe = add_lag_rolling_features(df)
    train_df, test_df = per_district_chronological_split(df_fe, train_frac=0.8)
    X_train, X_test, y_train, y_test, encoder = impute_and_encode(train_df, test_df)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(OUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUT_DIR / "X_test.csv", index=False)
    y_train.to_csv(OUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUT_DIR / "y_test.csv", index=False)
    joblib.dump(encoder, OUT_DIR / "encoder.joblib")

    print(f"X_train shape: {X_train.shape} | X_test shape: {X_test.shape}")
    print(f"Nulls -> X_train: {int(X_train.isna().sum().sum())}, X_test: {int(X_test.isna().sum().sum())}")
    print(f"Features ({len(X_train.columns)}): {list(X_train.columns)}")
    print(f"Saved feature-engineered splits to: {OUT_DIR}")


if __name__ == "__main__":
    main()
