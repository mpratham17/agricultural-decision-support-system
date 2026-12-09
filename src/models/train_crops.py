"""Train tuned Random Forest and XGBoost on crop-only feature-engineered data."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.models.metrics import evaluate_model

BASE_DIR = Path(__file__).resolve().parents[2]
FE_DIR = BASE_DIR / "data" / "processed_fe"
MODELS_DIR = BASE_DIR / "models"


def main() -> None:
    X_train = pd.read_csv(FE_DIR / "X_train.csv")
    X_test = pd.read_csv(FE_DIR / "X_test.csv")
    y_train = pd.read_csv(FE_DIR / "y_train.csv").squeeze("columns").to_numpy()
    y_test = pd.read_csv(FE_DIR / "y_test.csv").squeeze("columns").to_numpy()
    encoder = joblib.load(FE_DIR / "encoder.joblib")
    district_names = encoder.categories_[0]

    rf_params = {
        "n_estimators": 350,
        "max_depth": 18,
        "min_samples_leaf": 5,
        "max_features": 0.8,
        "random_state": 42,
        "n_jobs": -1,
    }
    rf_model = RandomForestRegressor(**rf_params)
    rf_model.fit(X_train, y_train)
    rf_metrics, rf_pred = evaluate_model(
        "Random Forest (Crops Only)", rf_model, X_test, y_test, district_names
    )

    xgb_params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "min_child_weight": 1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 10.0,
        "random_state": 42,
        "n_jobs": -1,
    }
    xgb_model = XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train)
    xgb_metrics, xgb_pred = evaluate_model(
        "XGBoost (Crops Only)", xgb_model, X_test, y_test, district_names
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_model, MODELS_DIR / "rf_tuned_model.joblib", compress=3)
    joblib.dump(xgb_model, MODELS_DIR / "xgb_tuned_model.joblib", compress=3)

    summary = {
        "random_forest_tuned": {"best_params": rf_params, **rf_metrics},
        "xgboost_tuned": {"best_params": xgb_params, **xgb_metrics},
    }
    (MODELS_DIR / "tuned_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    preds_df = pd.DataFrame(
        {
            "Actual_Modal_Price": y_test,
            "RF_Tuned_Pred": np.round(rf_pred, 2),
            "XGB_Tuned_Pred": np.round(xgb_pred, 2),
        }
    )
    preds_df.to_csv(FE_DIR / "test_predictions_tuned.csv", index=False)

    print("\n=== Crop-Only Tuned Models Comparison (Test Set) ===")
    print(f"{'Metric':<18} {'RF Tuned':>14} {'XGB Tuned':>14} {'Diff (XGB-RF)':>16}")
    for key, label in [
        ("rmse", "RMSE"),
        ("mape_pct", "MAPE (%)"),
        ("mae", "MAE"),
        ("r2", "R2"),
        ("acc_within_10pct", "Within +-10% (%)"),
        ("acc_within_20pct", "Within +-20% (%)"),
        ("acc_within_30pct", "Within +-30% (%)"),
    ]:
        rv = rf_metrics["overall"][key]
        xv = xgb_metrics["overall"][key]
        print(f"{label:<18} {rv:>14.4f} {xv:>14.4f} {xv - rv:>+16.4f}")


if __name__ == "__main__":
    main()
