"""Decision support engine evaluating Sell Now, Store & Sell, and Transport & Sell."""

from dataclasses import asdict, dataclass
import pandas as pd

from src.decision.data_loader import (
    DecisionData,
    get_available_markets,
    get_storage_options,
    get_transit_spoilage_rate,
    get_transport_cost,
)
from src.decision.forecaster import (
    PriceForecaster,
    forecast_horizon,
    predict_price,
)

# Approximate inter-district road distances (km) when exact distances are not supplied
_DISTRICT_PAIR_DISTANCES_KM: dict[frozenset[str], float] = {
    frozenset({"Kolar", "Chikkaballapur"}): 45.0,
    frozenset({"Kolar", "Tumkur"}): 120.0,
    frozenset({"Chikkaballapur", "Tumkur"}): 120.0,
}
_SAME_DISTRICT_DISTANCE_KM = 30.0
_DEFAULT_OTHER_DISTANCE_KM = 80.0


@dataclass(frozen=True)
class ActionEvaluation:
    """Profit, cost, and spoilage breakdown for a single decision option."""

    action: str
    net_profit: float
    gross_revenue: float
    total_cost: float
    spoilage_loss_qty: float
    remaining_qty: float
    expected_price_per_quintal: float
    details: dict


def estimate_distance_km(
    src_district: str,
    src_market: str,
    dst_district: str,
    dst_market: str,
) -> float:
    """Estimate approximate road distance (km) between two markets."""
    if src_district == dst_district and src_market == dst_market:
        return 0.0
    if src_district == dst_district:
        return _SAME_DISTRICT_DISTANCE_KM
    return _DISTRICT_PAIR_DISTANCES_KM.get(
        frozenset({src_district, dst_district}),
        _DEFAULT_OTHER_DISTANCE_KM,
    )


def _evaluate_sell_now(
    quantity_quintals: float,
    day0_price: float,
    date_str: str,
    market: str,
    district: str,
) -> ActionEvaluation:
    revenue = quantity_quintals * day0_price
    return ActionEvaluation(
        action="SELL_NOW",
        net_profit=round(revenue, 2),
        gross_revenue=round(revenue, 2),
        total_cost=0.0,
        spoilage_loss_qty=0.0,
        remaining_qty=round(quantity_quintals, 4),
        expected_price_per_quintal=round(day0_price, 2),
        details={
            "district": district,
            "market": market,
            "date": date_str,
        },
    )


def _evaluate_best_storage(
    data: DecisionData,
    forecaster: PriceForecaster,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    grade: str,
    quantity_quintals: float,
    start_date: pd.Timestamp,
    current_price: float | None,
) -> tuple[ActionEvaluation | None, list[dict]]:
    options = get_storage_options(data, commodity, variety)
    if not options:
        return None, []

    max_days = max(int(opt["max_days_in_storage"]) for opt in options)
    horizon = forecast_horizon(
        forecaster=forecaster,
        data=data,
        district=district,
        market=market,
        commodity=commodity,
        variety=variety,
        grade=grade,
        start_date=start_date,
        horizon_days=max_days,
        current_price=current_price,
    )
    price_by_day = {row["day_offset"]: row for row in horizon}

    best: ActionEvaluation | None = None
    for opt in options:
        opt_name = str(opt["storage_option"])
        daily_cost = float(opt["storage_cost_rs_per_quintal_per_day"])
        daily_spoilage_pct = float(opt["spoilage_pct_per_day"])
        opt_max_days = int(opt["max_days_in_storage"])

        for day in range(1, opt_max_days + 1):
            spoilage_frac = min(1.0, day * (daily_spoilage_pct / 100.0))
            remaining_qty = quantity_quintals * (1.0 - spoilage_frac)
            spoilage_loss_qty = quantity_quintals - remaining_qty
            storage_cost = quantity_quintals * day * daily_cost

            fc = price_by_day[day]
            future_price = float(fc["predicted_price"])
            gross_revenue = remaining_qty * future_price
            net_profit = gross_revenue - storage_cost

            if best is None or net_profit > best.net_profit:
                best = ActionEvaluation(
                    action="STORE_AND_SELL",
                    net_profit=round(net_profit, 2),
                    gross_revenue=round(gross_revenue, 2),
                    total_cost=round(storage_cost, 2),
                    spoilage_loss_qty=round(spoilage_loss_qty, 4),
                    remaining_qty=round(remaining_qty, 4),
                    expected_price_per_quintal=round(future_price, 2),
                    details={
                        "storage_option": opt_name,
                        "hold_days": day,
                        "sell_date": fc["date"],
                        "daily_storage_cost_per_q": daily_cost,
                        "daily_spoilage_pct": daily_spoilage_pct,
                    },
                )

    return best, horizon


def _evaluate_best_transport(
    data: DecisionData,
    forecaster: PriceForecaster,
    src_district: str,
    src_market: str,
    commodity: str,
    variety: str,
    grade: str,
    quantity_quintals: float,
    target_date: pd.Timestamp,
    candidate_markets: list[dict] | None,
) -> ActionEvaluation | None:
    if candidate_markets is not None:
        targets = [
            (
                str(c["district"]),
                str(c["market"]),
                float(
                    c.get(
                        "distance_km",
                        estimate_distance_km(
                            src_district, src_market, c["district"], c["market"]
                        ),
                    )
                ),
                c.get("distance_km") is None,
            )
            for c in candidate_markets
            if not (c["district"] == src_district and c["market"] == src_market)
        ]
    else:
        available = get_available_markets(data, commodity, variety, grade)
        targets = [
            (
                dst_d,
                dst_m,
                estimate_distance_km(src_district, src_market, dst_d, dst_m),
                True,
            )
            for dst_d, dst_m in available
            if not (dst_d == src_district and dst_m == src_market)
        ]

    if not targets:
        return None

    transit_spoilage_pct_per_100km = get_transit_spoilage_rate(
        data, commodity, variety
    )

    best: ActionEvaluation | None = None
    for dst_district, dst_market, distance_km, is_approx in targets:
        dest_price = predict_price(
            forecaster=forecaster,
            data=data,
            district=dst_district,
            market=dst_market,
            commodity=commodity,
            variety=variety,
            grade=grade,
            target_date=target_date,
        )
        transport_per_q, loading_per_q = get_transport_cost(
            data, commodity, variety, distance_km
        )
        total_cost = quantity_quintals * (transport_per_q + loading_per_q)

        spoilage_frac = min(
            1.0, (distance_km / 100.0) * (transit_spoilage_pct_per_100km / 100.0)
        )
        remaining_qty = quantity_quintals * (1.0 - spoilage_frac)
        spoilage_loss_qty = quantity_quintals - remaining_qty

        gross_revenue = remaining_qty * dest_price
        net_profit = gross_revenue - total_cost

        if best is None or net_profit > best.net_profit:
            best = ActionEvaluation(
                action="TRANSPORT_AND_SELL",
                net_profit=round(net_profit, 2),
                gross_revenue=round(gross_revenue, 2),
                total_cost=round(total_cost, 2),
                spoilage_loss_qty=round(spoilage_loss_qty, 4),
                remaining_qty=round(remaining_qty, 4),
                expected_price_per_quintal=round(dest_price, 2),
                details={
                    "destination_district": dst_district,
                    "destination_market": dst_market,
                    "distance_km": round(distance_km, 1),
                    "distance_is_approximate": is_approx,
                    "transport_cost_per_q": transport_per_q,
                    "loading_unloading_per_q": loading_per_q,
                    "transit_spoilage_pct_per_100km": transit_spoilage_pct_per_100km,
                    "sell_date": target_date.strftime("%Y-%m-%d"),
                },
            )

    return best


def recommend_action(
    data: DecisionData,
    forecaster: PriceForecaster,
    district: str,
    market: str,
    commodity: str,
    variety: str,
    quantity_quintals: float,
    grade: str = "FAQ",
    date: str | pd.Timestamp | None = None,
    current_price: float | None = None,
    candidate_markets: list[dict] | None = None,
) -> dict:
    """Evaluate Sell Now, Store & Sell, and Transport & Sell, and return the best option."""
    if quantity_quintals <= 0:
        raise ValueError("quantity_quintals must be positive.")

    if date is None:
        series_mask = (
            (data.prices["District"] == district)
            & (data.prices["Market"] == market)
            & (data.prices["Commodity"] == commodity)
            & (data.prices["Variety"] == variety)
            & (data.prices["Grade"] == grade)
        )
        subset = data.prices[series_mask]
        target_ts = (
            subset["Arrival_Date"].max()
            if not subset.empty
            else data.prices["Arrival_Date"].max()
        )
    else:
        target_ts = pd.Timestamp(date)

    best_storage, horizon = _evaluate_best_storage(
        data=data,
        forecaster=forecaster,
        district=district,
        market=market,
        commodity=commodity,
        variety=variety,
        grade=grade,
        quantity_quintals=quantity_quintals,
        start_date=target_ts,
        current_price=current_price,
    )

    if horizon:
        day0_price = float(horizon[0]["predicted_price"])
        day0_date = str(horizon[0]["date"])
    else:
        day0_price = (
            float(current_price)
            if current_price is not None
            else predict_price(
                forecaster, data, district, market, commodity, variety, grade, target_ts
            )
        )
        day0_date = target_ts.strftime("%Y-%m-%d")

    sell_now = _evaluate_sell_now(
        quantity_quintals=quantity_quintals,
        day0_price=day0_price,
        date_str=day0_date,
        market=market,
        district=district,
    )

    best_transport = _evaluate_best_transport(
        data=data,
        forecaster=forecaster,
        src_district=district,
        src_market=market,
        commodity=commodity,
        variety=variety,
        grade=grade,
        quantity_quintals=quantity_quintals,
        target_date=target_ts,
        candidate_markets=candidate_markets,
    )

    candidates = [opt for opt in (sell_now, best_storage, best_transport) if opt is not None]
    ranked = sorted(candidates, key=lambda o: o.net_profit, reverse=True)
    winner = ranked[0]

    return {
        "recommended_action": winner.action,
        "best_net_profit": winner.net_profit,
        "profit_gain_vs_sell_now": round(winner.net_profit - sell_now.net_profit, 2),
        "quantity_quintals": quantity_quintals,
        "query": {
            "district": district,
            "market": market,
            "commodity": commodity,
            "variety": variety,
            "grade": grade,
            "date": day0_date,
        },
        "ranked_options": [asdict(opt) for opt in ranked],
    }
