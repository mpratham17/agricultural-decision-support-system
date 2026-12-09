"""CLI runner for the crop sell/store/transport decision support engine."""

import argparse
import json

from src.decision.data_loader import load_decision_data
from src.decision.engine import recommend_action
from src.decision.forecaster import load_forecaster


def _parse_candidate_market(spec: str) -> dict:
    """Parse 'District:Market:DistanceKm' into a candidate market dict."""
    parts = [p.strip() for p in spec.split(":")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"Invalid --candidate-market '{spec}'. Expected 'District:Market:DistanceKm'."
        )
    district, market, dist_str = parts
    try:
        distance_km = float(dist_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid distance '{dist_str}' in --candidate-market '{spec}'."
        ) from exc
    return {"district": district, "market": market, "distance_km": distance_km}


def _format_summary(result: dict) -> str:
    q = result["query"]
    lines = [
        "=== Crop Decision Support Recommendation ===",
        f"Crop: {q['commodity']} ({q['variety']}, Grade: {q['grade']})",
        f"Origin: {q['market']} ({q['district']}) | Date: {q['date']} | Qty: {result['quantity_quintals']} q",
        "",
        f"RECOMMENDED ACTION : {result['recommended_action']}",
        f"BEST NET PROFIT    : Rs. {result['best_net_profit']:,.2f}",
        f"GAIN VS SELL NOW   : Rs. {result['profit_gain_vs_sell_now']:+,.2f}",
        "",
        "--- Ranked Options ---",
    ]

    for idx, opt in enumerate(result["ranked_options"], start=1):
        lines.append(
            f"{idx}. {opt['action']} | Net: Rs. {opt['net_profit']:,.2f} | "
            f"Gross: Rs. {opt['gross_revenue']:,.2f} | Cost: Rs. {opt['total_cost']:,.2f} | "
            f"Spoilage: {opt['spoilage_loss_qty']} q | Price: Rs. {opt['expected_price_per_quintal']:,.2f}/q"
        )
        details = opt["details"]
        if opt["action"] == "STORE_AND_SELL":
            lines.append(
                f"   -> Option: {details['storage_option']}, Hold: {details['hold_days']} days "
                f"(Sell on {details['sell_date']})"
            )
        elif opt["action"] == "TRANSPORT_AND_SELL":
            approx_tag = " (approx)" if details.get("distance_is_approximate") else ""
            lines.append(
                f"   -> Destination: {details['destination_market']} ({details['destination_district']}), "
                f"Distance: {details['distance_km']} km{approx_tag}"
            )
        else:
            lines.append(
                f"   -> Sell immediately at {details['market']} ({details['district']})"
            )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend whether to sell now, store, or transport a crop for maximum profit."
    )
    parser.add_argument("--district", required=True, help="Origin district (e.g. Kolar)")
    parser.add_argument("--market", required=True, help="Origin market (e.g. Kolar)")
    parser.add_argument("--commodity", required=True, help="Commodity name (e.g. Tomato)")
    parser.add_argument("--variety", required=True, help="Variety/crop name (e.g. Tomato)")
    parser.add_argument("--quantity", type=float, required=True, help="Quantity in quintals")
    parser.add_argument("--grade", default="FAQ", help="Grade (default: FAQ)")
    parser.add_argument("--date", default=None, help="Target date YYYY-MM-DD (optional)")
    parser.add_argument(
        "--current-price",
        type=float,
        default=None,
        help="Optional current local market price (Rs/quintal)",
    )
    parser.add_argument(
        "--candidate-market",
        action="append",
        type=_parse_candidate_market,
        default=None,
        help="Optional candidate market as 'District:Market:DistanceKm' (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON")

    args = parser.parse_args()
    data = load_decision_data()
    forecaster = load_forecaster(data)

    result = recommend_action(
        data=data,
        forecaster=forecaster,
        district=args.district,
        market=args.market,
        commodity=args.commodity,
        variety=args.variety,
        quantity_quintals=args.quantity,
        grade=args.grade,
        date=args.date,
        current_price=args.current_price,
        candidate_markets=args.candidate_market,
    )

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_summary(result))


if __name__ == "__main__":
    main()
