"""Hyperparameter tuning for Random Forest and XGBoost on lag/rolling features using TimeSeriesSplit."""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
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

    order = (
        X_train[["Year", "Month", "Day"]]
        .assign(_idx=np.arange(len(X_train)))
        .sort_values(["Year", "Month", "Day"])["_idx"]
        .to_numpy()
    )
    X_train_sorted = X_train.iloc[order].reset_index(drop=True)
    y_train_sorted = y_train[order]

    tscv = TimeSeriesSplit(n_splits=3)

    rf_param_dist = {
        "n_estimators": [150, 250, 350],
        "max_depth": [12, 18, 25, None],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [0.6, 0.8, 1.0],
    }
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=rf_param_dist,
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        random_state=42,
        n_jobs=1,
        verbose=1,
    )
    rf_search.fit(X_train_sorted, y_train_sorted)
    rf_best = rf_search.best_estimator_
    print("Best RF Params:", rf_search.best_params_)
    rf_metrics, rf_pred = evaluate_model(
        "Random Forest", rf_best, X_test, y_test, district_names
    )

    xgb_param_dist = {
        "n_estimators": [300, 500, 700],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [4, 6, 8, 10],
        "min_child_weight": [1, 3, 5, 10],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    }
    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1),
        param_distributions=xgb_param_dist,
        n_iter=12,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        random_state=42,
        n_jobs=1,
        verbose=1,
    )
    xgb_search.fit(X_train_sorted, y_train_sorted)
    xgb_best = xgb_search.best_estimator_
    print("Best XGB Params:", xgb_search.best_params_)
    xgb_metrics, xgb_pred = evaluate_model(
        "XGBoost", xgb_best, X_test, y_test, district_names
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_best, MODELS_DIR / "rf_tuned_model.joblib", compress=3)
    joblib.dump(xgb_best, MODELS_DIR / "xgb_tuned_model.joblib", compress=3)

    summary = {
        "random_forest_tuned": {
            "best_params": rf_search.best_params_,
            **rf_metrics,
        },
        "xgboost_tuned": {
            "best_params": xgb_search.best_params_,
            **xgb_metrics,
        },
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


if __name__ == "__main__":
    main()
