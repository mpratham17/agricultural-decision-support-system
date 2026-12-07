"""Clean and merge agricultural price CSVs for ML modeling (target: Modal_Price)."""

from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = DATA_DIR / "cleaned_agricultural_prices.csv"
KEY_COLUMNS = ["Arrival_Date", "District", "Market", "Commodity", "Variety", "Grade"]


def load_raw_data(data_dir: Path) -> pd.DataFrame:
    """Load all raw district/year CSV files, excluding the cleaned output file."""
    csv_files = sorted(
        p for p in data_dir.glob("*.csv") if p.name != OUTPUT_PATH.name
    )
    if not csv_files:
        raise FileNotFoundError(f"No raw CSV files found in {data_dir}")
    return pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)


def standardize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and canonicalize Commodity and Variety names."""
    df = df.copy()
    for col in ["District", "Market", "Commodity", "Variety", "Grade"]:
        df[col] = df[col].astype(str).str.strip()

    # Use Commodity_Code to unify spelling variants to the most frequent name.
    canonical_commodity = (
        df.groupby("Commodity_Code")["Commodity"]
        .agg(lambda s: s.value_counts().index[0])
    )
    df["Commodity"] = df["Commodity_Code"].map(canonical_commodity)
    df["Variety"] = df["Variety"].replace({"other": "Other"})
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Select useful columns, deduplicate, parse dates, and add time features."""
    df = standardize_text_columns(df)

    # Keep only ML-relevant columns (drop State, Commodity_Code, Min_Price, Max_Price).
    df = df[KEY_COLUMNS + ["Modal_Price"]].copy()

    # Remove exact duplicates, then aggregate remaining key-duplicates by median price.
    df = df.drop_duplicates()
    df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], format="%d/%m/%Y")
    df = (
        df.groupby(KEY_COLUMNS, as_index=False)["Modal_Price"]
        .median()
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    # Extract numeric calendar features for ML models.
    df["Year"] = df["Arrival_Date"].dt.year
    df["Month"] = df["Arrival_Date"].dt.month
    df["Day"] = df["Arrival_Date"].dt.day
    df["DayOfWeek"] = df["Arrival_Date"].dt.dayofweek
    df["DayOfYear"] = df["Arrival_Date"].dt.dayofyear
    df["Arrival_Date"] = df["Arrival_Date"].dt.strftime("%Y-%m-%d")

    ordered_cols = [
        "Arrival_Date",
        "Year",
        "Month",
        "Day",
        "DayOfWeek",
        "DayOfYear",
        "District",
        "Market",
        "Commodity",
        "Variety",
        "Grade",
        "Modal_Price",
    ]
    return df[ordered_cols]


def main() -> None:
    raw_df = load_raw_data(DATA_DIR)
    cleaned_df = clean_dataset(raw_df)
    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Raw rows: {len(raw_df):,}")
    print(f"Cleaned rows: {len(cleaned_df):,}")
    print(f"Columns ({len(cleaned_df.columns)}): {list(cleaned_df.columns)}")
    print(f"Nulls: {int(cleaned_df.isna().sum().sum())}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
