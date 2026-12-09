"""Data loading and lookup utilities for the decision support engine."""

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = BASE_DIR / "data"


@dataclass(frozen=True)
class DecisionData:
    """Container for price history, spoilage, and transport rate datasets."""

    prices: pd.DataFrame
    storage_spoilage: pd.DataFrame
    transit_spoilage: pd.DataFrame
    transport_rates: pd.DataFrame


def load_decision_data(data_dir: Path | None = None) -> DecisionData:
    """Load all datasets required by the decision support engine."""
    root = data_dir or DEFAULT_DATA_DIR
    prices = pd.read_csv(root / "cleaned_agricultural_prices.csv")
    prices["Arrival_Date"] = pd.to_datetime(prices["Arrival_Date"])
    prices = prices.sort_values("Arrival_Date").reset_index(drop=True)

    storage = pd.read_csv(root / "storage_spoilage.csv")
    transit = pd.read_csv(root / "transit_spoilage.csv")
    transport = pd.read_csv(root / "transport_rates.csv")

    return DecisionData(
        prices=prices,
        storage_spoilage=storage,
        transit_spoilage=transit,
        transport_rates=transport,
    )


def _filter_by_commodity_variety(
    df: pd.DataFrame, commodity: str, variety: str | None
) -> pd.DataFrame:
    """Match (commodity, variety) -> (commodity, crop), falling back to commodity only."""
    if variety is not None:
        exact = df[(df["commodity"] == commodity) & (df["crop"] == variety)]
        if not exact.empty:
            return exact

    by_comm = df[df["commodity"] == commodity]
    if by_comm.empty:
        raise ValueError(f"Commodity '{commodity}' not found in lookup table.")
    return by_comm


def get_storage_options(
    data: DecisionData, commodity: str, variety: str | None = None
) -> list[dict]:
    """Return available storage options with daily cost, spoilage %, and max days."""
    matched = _filter_by_commodity_variety(data.storage_spoilage, commodity, variety)
    # If falling back to commodity-level without variety, deduplicate by storage_option
    if variety is None or matched["crop"].nunique() > 1:
        matched = (
            matched.groupby("storage_option", as_index=False)
            .agg(
                {
                    "storage_cost_rs_per_quintal_per_day": "mean",
                    "spoilage_pct_per_day": "mean",
                    "max_days_in_storage": "min",
                }
            )
        )
    return matched[
        [
            "storage_option",
            "storage_cost_rs_per_quintal_per_day",
            "spoilage_pct_per_day",
            "max_days_in_storage",
        ]
    ].to_dict(orient="records")


def get_transit_spoilage_rate(
    data: DecisionData, commodity: str, variety: str | None = None
) -> float:
    """Return transit spoilage percentage per 100 km."""
    matched = _filter_by_commodity_variety(data.transit_spoilage, commodity, variety)
    return float(matched["transit_spoilage_pct_per_100km"].mean())


def get_transport_cost(
    data: DecisionData,
    commodity: str,
    variety: str | None,
    distance_km: float,
) -> tuple[float, float]:
    """Return (transport_cost_rs_per_quintal, loading_unloading_rs_per_quintal) for a distance."""
    if distance_km < 0:
        raise ValueError("distance_km must be non-negative.")

    matched = _filter_by_commodity_variety(data.transport_rates, commodity, variety)
    if variety is None or matched["crop"].nunique() > 1:
        matched = (
            matched.groupby(["distance_from_km", "distance_to_km"], as_index=False)
            .agg(
                {
                    "transport_cost_rs_per_quintal": "mean",
                    "loading_unloading_rs_per_quintal": "mean",
                }
            )
        )

    matched = matched.sort_values("distance_from_km").reset_index(drop=True)
    if distance_km == 0:
        row = matched.iloc[0]
    else:
        band = matched[
            (matched["distance_from_km"] < distance_km)
            & (distance_km <= matched["distance_to_km"])
        ]
        if not band.empty:
            row = band.iloc[0]
        elif distance_km > matched["distance_to_km"].max():
            row = matched.iloc[-1]
        else:
            row = matched.iloc[0]

    return (
        float(row["transport_cost_rs_per_quintal"]),
        float(row["loading_unloading_rs_per_quintal"]),
    )


def get_latest_series_history(
    data: DecisionData,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    grade: str = "FAQ",
) -> pd.DataFrame:
    """Return historical price rows for a specific market-commodity-variety-grade series."""
    df = data.prices
    mask = (
        (df["District"] == district)
        & (df["Market"] == market)
        & (df["Commodity"] == commodity)
        & (df["Variety"] == variety)
        & (df["Grade"] == grade)
    )
    return df[mask].sort_values("Arrival_Date").reset_index(drop=True)


def get_available_markets(
    data: DecisionData,
    commodity: str,
    variety: str | None = None,
    grade: str | None = None,
) -> list[tuple[str, str]]:
    """Return sorted unique (District, Market) pairs trading the given commodity."""
    df = data.prices
    mask = df["Commodity"] == commodity
    if variety is not None:
        mask &= df["Variety"] == variety
    if grade is not None:
        mask &= df["Grade"] == grade

    pairs = df.loc[mask, ["District", "Market"]].drop_duplicates()
    return sorted(
        (str(row.District), str(row.Market)) for row in pairs.itertuples(index=False)
    )
