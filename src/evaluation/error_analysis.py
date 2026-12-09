"""Error analysis and visualization for tuned Random Forest and XGBoost models."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models.metrics import decode_categoricals

BASE_DIR = Path(__file__).resolve().parents[2]
FE_DIR = BASE_DIR / "data" / "processed_fe"
MODELS_DIR = BASE_DIR / "models"
DOCS_DIR = BASE_DIR / "docs"
FIG_DIR = DOCS_DIR / "figures"


def save_actual_vs_predicted(df: pd.DataFrame) -> None:
    """Plot Actual vs Predicted scatter for both tuned models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    max_val = max(df["Actual"].max(), df["RF_Pred"].max(), df["XGB_Pred"].max())
    for ax, col, title, color in [
        (axes[0], "RF_Pred", "Random Forest (Tuned)", "#1f77b4"),
        (axes[1], "XGB_Pred", "XGBoost (Tuned)", "#ff7f0e"),
    ]:
        ax.scatter(df["Actual"], df[col], alpha=0.25, s=10, color=color)
        ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.2, label="Ideal (y=x)")
        ax.set_title(title)
        ax.set_xlabel("Actual Modal_Price (INR)")
        ax.set_ylabel("Predicted Modal_Price (INR)")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle("Actual vs. Predicted Modal_Price (Test Set, n=16,725)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)


def save_error_by_tier_and_dist(df: pd.DataFrame) -> None:
    """Plot percentage error histogram and MAPE by price tier."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    rf_pe = df["RF_Pct_Error"].clip(upper=100)
    xgb_pe = df["XGB_Pct_Error"].clip(upper=100)
    axes[0].hist(rf_pe, bins=30, alpha=0.55, label="RF Tuned", color="#1f77b4")
    axes[0].hist(xgb_pe, bins=30, alpha=0.55, label="XGB Tuned", color="#ff7f0e")
    axes[0].set_title("Percentage Error Distribution (Clipped at 100%)")
    axes[0].set_xlabel("Absolute Percentage Error (%)")
    axes[0].set_ylabel("Row Count")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    tiers = ["<500", "500-2k", "2k-10k", ">10k"]
    tier_grp = df.groupby("Price_Tier", observed=False)[["RF_Pct_Error", "XGB_Pct_Error"]].mean()
    x = np.arange(len(tiers))
    width = 0.36
    axes[1].bar(x - width / 2, tier_grp.loc[tiers, "RF_Pct_Error"], width, label="RF Tuned", color="#1f77b4")
    axes[1].bar(x + width / 2, tier_grp.loc[tiers, "XGB_Pct_Error"], width, label="XGB Tuned", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tiers)
    axes[1].set_title("Mean Absolute Percentage Error (MAPE) by Price Tier")
    axes[1].set_xlabel("Actual Modal_Price Tier (INR)")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "residual_and_error_distribution.png", dpi=150)
    plt.close(fig)


def save_district_and_commodity_chart(df: pd.DataFrame) -> pd.DataFrame:
    """Plot per-district MAPE and top 10 highest-MAE commodities."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    dist_grp = df.groupby("District")[["RF_Pct_Error", "XGB_Pct_Error"]].mean()
    districts = list(dist_grp.index)
    x = np.arange(len(districts))
    width = 0.36
    axes[0].bar(x - width / 2, dist_grp["RF_Pct_Error"], width, label="RF Tuned", color="#1f77b4")
    axes[0].bar(x + width / 2, dist_grp["XGB_Pct_Error"], width, label="XGB Tuned", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(districts)
    axes[0].set_title("MAPE (%) by District")
    axes[0].set_ylabel("MAPE (%)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    comm_stats = (
        df.groupby("Commodity")
        .agg(
            rows=("Actual", "size"),
            mean_price=("Actual", "mean"),
            rf_mae=("RF_Abs_Error", "mean"),
            xgb_mae=("XGB_Abs_Error", "mean"),
            rf_mape=("RF_Pct_Error", "mean"),
            xgb_mape=("XGB_Pct_Error", "mean"),
        )
    )
    top10 = comm_stats[comm_stats["rows"] >= 20].sort_values("rf_mae", ascending=False).head(10)
    y_pos = np.arange(len(top10))
    axes[1].barh(y_pos - 0.2, top10["rf_mae"], height=0.38, label="RF Tuned", color="#1f77b4")
    axes[1].barh(y_pos + 0.2, top10["xgb_mae"], height=0.38, label="XGB Tuned", color="#ff7f0e")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top10.index)
    axes[1].invert_yaxis()
    axes[1].set_title("Top 10 Highest-MAE Commodities (n >= 20)")
    axes[1].set_xlabel("Mean Absolute Error (INR)")
    axes[1].legend()
    axes[1].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "district_commodity_errors.png", dpi=150)
    plt.close(fig)
    return top10


def save_feature_importance_chart(feature_names: list[str]) -> None:
    """Plot top 10 feature importances for both tuned models."""
    rf = joblib.load(MODELS_DIR / "rf_tuned_model.joblib")
    xgb = joblib.load(MODELS_DIR / "xgb_tuned_model.joblib")

    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "RF": rf.feature_importances_,
            "XGB": xgb.feature_importances_,
        }
    ).sort_values("RF", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(9, 5))
    y_pos = np.arange(len(imp_df))
    ax.barh(y_pos - 0.2, imp_df["RF"], height=0.38, label="RF Tuned", color="#1f77b4")
    ax.barh(y_pos + 0.2, imp_df["XGB"], height=0.38, label="XGB Tuned", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(imp_df["Feature"])
    ax.invert_yaxis()
    ax.set_title("Top 10 Feature Importances (RF Tuned vs. XGB Tuned)")
    ax.set_xlabel("Importance Score")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X_test = pd.read_csv(FE_DIR / "X_test.csv")
    encoder = joblib.load(FE_DIR / "encoder.joblib")
    preds = pd.read_csv(FE_DIR / "test_predictions_tuned.csv")

    decoded = decode_categoricals(X_test, encoder)
    df = pd.concat(
        [
            X_test[["Year", "Month", "Day", "days_since_last"]],
            decoded,
            preds,
        ],
        axis=1,
    ).rename(
        columns={
            "Actual_Modal_Price": "Actual",
            "RF_Tuned_Pred": "RF_Pred",
            "XGB_Tuned_Pred": "XGB_Pred",
        }
    )

    df["RF_Abs_Error"] = (df["Actual"] - df["RF_Pred"]).abs()
    df["XGB_Abs_Error"] = (df["Actual"] - df["XGB_Pred"]).abs()
    df["RF_Pct_Error"] = df["RF_Abs_Error"] / df["Actual"] * 100.0
    df["XGB_Pct_Error"] = df["XGB_Abs_Error"] / df["Actual"] * 100.0
    df["Price_Tier"] = pd.cut(
        df["Actual"],
        bins=[0, 500, 2000, 10000, np.inf],
        labels=["<500", "500-2k", "2k-10k", ">10k"],
    )

    save_actual_vs_predicted(df)
    save_error_by_tier_and_dist(df)
    save_district_and_commodity_chart(df)
    save_feature_importance_chart(list(X_test.columns))
    print(f"Saved error analysis charts to: {FIG_DIR}")


if __name__ == "__main__":
    main()
