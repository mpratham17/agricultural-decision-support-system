"""Shared regression metrics, evaluation, and category decoding helpers."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

CATEGORICAL_FEATURES = ["District", "Market", "Commodity", "Variety", "Grade"]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return RMSE, MAPE (%), MAE, and R2 for regression predictions."""
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_model(
    name: str, model, X_test: pd.DataFrame, y_test: np.ndarray, district_names
) -> tuple[dict, np.ndarray]:
    """Compute overall, per-district, and tolerance accuracy metrics."""
    y_pred = model.predict(X_test)
    overall = compute_metrics(y_test, y_pred)
    pct_err = np.abs(y_test - y_pred) / y_test * 100.0
    overall["acc_within_10pct"] = float((pct_err <= 10).mean() * 100.0)
    overall["acc_within_20pct"] = float((pct_err <= 20).mean() * 100.0)
    overall["acc_within_30pct"] = float((pct_err <= 30).mean() * 100.0)

    per_district = {}
    for code, dist_name in enumerate(district_names):
        mask = X_test["District"].to_numpy() == code
        if mask.any():
            m = compute_metrics(y_test[mask], y_pred[mask])
            per_district[str(dist_name)] = {"rows": int(mask.sum()), **m}

    print(f"\n=== {name} (Tuned, Lag+Rolling Features) ===")
    print(
        f"RMSE: {overall['rmse']:.2f} | MAPE: {overall['mape_pct']:.2f}% | "
        f"MAE: {overall['mae']:.2f} | R2: {overall['r2']:.4f}"
    )
    print(
        f"Tolerance Accuracy -> +-10%: {overall['acc_within_10pct']:.2f}% | "
        f"+-20%: {overall['acc_within_20pct']:.2f}% | +-30%: {overall['acc_within_30pct']:.2f}%"
    )
    for dist, m in per_district.items():
        print(
            f"  {dist} (n={m['rows']:,}): RMSE={m['rmse']:.2f}, "
            f"MAPE={m['mape_pct']:.2f}%, MAE={m['mae']:.2f}, R2={m['r2']:.4f}"
        )
    return {"overall": overall, "per_district": per_district}, y_pred


def decode_categoricals(df: pd.DataFrame, encoder) -> pd.DataFrame:
    """Map encoded integer categories back to labels, preserving -1 as 'Unknown'."""
    decoded = pd.DataFrame(index=df.index)
    for col, categories in zip(CATEGORICAL_FEATURES, encoder.categories_):
        mapping = {idx: str(label) for idx, label in enumerate(categories)}
        mapping[-1] = "Unknown"
        decoded[col] = df[col].map(mapping).fillna("Unknown")
    return decoded
