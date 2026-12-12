"""FastAPI backend connecting KrishiNiti UI to the Random Forest decision engine."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.decision.data_loader import DecisionData, load_decision_data
from src.decision.engine import recommend_action
from src.decision.forecaster import PriceForecaster, forecast_horizon, load_forecaster

STATIC_DIR = Path(__file__).resolve().parent / "static"


class CandidateMarketInput(BaseModel):
    district: str
    market: str
    distance_km: float | None = Field(default=None, ge=0)


class RecommendRequest(BaseModel):
    district: str
    market: str
    commodity: str
    variety: str
    grade: str = "FAQ"
    quantity_quintals: float = Field(gt=0)
    date: str | None = None
    current_price: float | None = Field(default=None, gt=0)
    horizon_days: int = Field(default=14, ge=1, le=30)
    candidate_markets: list[CandidateMarketInput] | None = None


class ForecastRequest(BaseModel):
    district: str
    market: str
    commodity: str
    variety: str
    grade: str = "FAQ"
    start_date: str | None = None
    horizon_days: int = Field(default=14, ge=1, le=30)
    current_price: float | None = Field(default=None, gt=0)


def build_catalog(data: DecisionData) -> dict[str, Any]:
    """Build cascading dropdown options and latest recorded prices from price history."""
    df = data.prices

    markets_by_district: dict[str, list[str]] = {
        str(dist): sorted(grp["Market"].astype(str).unique().tolist())
        for dist, grp in df.groupby("District")
    }
    varieties_by_commodity: dict[str, list[str]] = {
        str(comm): sorted(grp["Variety"].astype(str).unique().tolist())
        for comm, grp in df.groupby("Commodity")
    }
    grades_by_comm_var: dict[str, list[str]] = {
        f"{comm}||{var}": sorted(grp["Grade"].astype(str).unique().tolist())
        for (comm, var), grp in df.groupby(["Commodity", "Variety"])
    }

    latest_rows = (
        df.sort_values("Arrival_Date")
        .groupby(["District", "Market", "Commodity", "Variety", "Grade"], as_index=False)
        .last()
    )
    series_latest: dict[str, dict[str, Any]] = {}
    for row in latest_rows.itertuples(index=False):
        key = f"{row.District}||{row.Market}||{row.Commodity}||{row.Variety}||{row.Grade}"
        series_latest[key] = {
            "latest_date": row.Arrival_Date.strftime("%Y-%m-%d"),
            "latest_price": round(float(row.Modal_Price), 2),
        }

    return {
        "date_range": {
            "min": df["Arrival_Date"].min().strftime("%Y-%m-%d"),
            "max": df["Arrival_Date"].max().strftime("%Y-%m-%d"),
        },
        "districts": sorted(markets_by_district.keys()),
        "markets_by_district": markets_by_district,
        "commodities": sorted(varieties_by_commodity.keys()),
        "varieties_by_commodity": varieties_by_commodity,
        "grades_by_commodity_variety": grades_by_comm_var,
        "series_latest": series_latest,
    }


@asynccontextmanager
async def lifespan(application: FastAPI):
    data = load_decision_data()
    forecaster = load_forecaster(data)
    application.state.data = data
    application.state.forecaster = forecaster
    application.state.catalog = build_catalog(data)
    yield


app = FastAPI(
    title="KrishiNiti — Smart Farm Strategy",
    description="Farmer-friendly decision support powered by Random Forest price forecasting.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_engine_state() -> tuple[DecisionData, PriceForecaster, dict[str, Any]]:
    data = getattr(app.state, "data", None)
    forecaster = getattr(app.state, "forecaster", None)
    catalog = getattr(app.state, "catalog", None)
    if data is None or forecaster is None or catalog is None:
        data = load_decision_data()
        forecaster = load_forecaster(data)
        catalog = build_catalog(data)
        app.state.data = data
        app.state.forecaster = forecaster
        app.state.catalog = catalog
    return data, forecaster, catalog


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": "KrishiNiti", "model": "rf_tuned_model.joblib"}


@app.get("/api/catalog")
@app.get("/api/options")
def get_catalog() -> dict[str, Any]:
    _, _, catalog = _get_engine_state()
    return catalog


@app.post("/api/forecast")
def forecast(req: ForecastRequest) -> dict[str, Any]:
    data, forecaster, _ = _get_engine_state()
    try:
        horizon = forecast_horizon(
            forecaster=forecaster,
            data=data,
            district=req.district,
            market=req.market,
            commodity=req.commodity,
            variety=req.variety,
            grade=req.grade,
            start_date=req.start_date,
            horizon_days=req.horizon_days,
            current_price=req.current_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "query": {
            "district": req.district,
            "market": req.market,
            "commodity": req.commodity,
            "variety": req.variety,
            "grade": req.grade,
            "start_date": horizon[0]["date"] if horizon else req.start_date,
            "horizon_days": req.horizon_days,
        },
        "price_forecast": horizon,
    }


@app.post("/api/recommend")
def recommend(req: RecommendRequest) -> dict[str, Any]:
    data, forecaster, _ = _get_engine_state()
    candidates = (
        [c.model_dump(exclude_none=True) for c in req.candidate_markets]
        if req.candidate_markets is not None
        else None
    )

    try:
        result = recommend_action(
            data=data,
            forecaster=forecaster,
            district=req.district,
            market=req.market,
            commodity=req.commodity,
            variety=req.variety,
            quantity_quintals=req.quantity_quintals,
            grade=req.grade,
            date=req.date,
            current_price=req.current_price,
            candidate_markets=candidates,
        )
        horizon = forecast_horizon(
            forecaster=forecaster,
            data=data,
            district=req.district,
            market=req.market,
            commodity=req.commodity,
            variety=req.variety,
            grade=req.grade,
            start_date=result["query"]["date"],
            horizon_days=req.horizon_days,
            current_price=req.current_price,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {**result, "price_forecast": horizon}


@app.get("/")
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not built yet.")
    return FileResponse(index_file)
