"""StockReason — FastAPI Production Intelligence Backend."""

import asyncio
from contextlib import asynccontextmanager, suppress
import logging
import os
import time
import re
from threading import Lock
from typing import Literal
from starlette.responses import JSONResponse
from pathlib import Path
from typing import Optional, Dict, Any

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from src.utils.calendar import parse_observation_date

from api.dashboard import DashboardUnavailable, active_dashboard, dashboard_store, router as dashboard_router
from api.risk_first import router as risk_first_router
from api.risk_modules import router as risk_modules_router
from api.data_hub import StockReasonDataHub
from api.service import StockReasonAPIService
from src.utils.config import RESULTS_FIGURES_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("stockreason_api")

@asynccontextmanager
async def lifespan(app):
    try:
        from scripts.sync_hf_data import ensure_datasets_ready

        ensure_datasets_ready(Path(__file__).resolve().parents[1] / "data")
    except Exception:
        logger.warning("First-instance dataset bootstrap skipped or failed", exc_info=True)
    try:
        active_dashboard(app.state.dashboard_store).verified(force=True)
    except DashboardUnavailable as error:
        logger.warning("Dashboard bundle unavailable: %s", error)
    try:
        data_hub.dataset_manifest()
    except Exception:
        logger.exception("Initial dataset manifest unavailable")
    refresh_task = None
    if getattr(app.state, "auto_refresh", False):
        from scripts.refresh.automatic import run_checks

        refresh_task = asyncio.create_task(run_checks(Path(__file__).resolve().parents[1]))
    try:
        yield
    finally:
        if refresh_task is not None:
            refresh_task.cancel()
            with suppress(asyncio.CancelledError):
                await refresh_task


app = FastAPI(
    title="StockReason Intelligence API",
    description="Multi-Horizon Quantitative Forecasting & Decision Support API for Indian Equity Markets",
    version="0.14.0", lifespan=lifespan,
)

app.add_middleware(GZipMiddleware, minimum_size=1024)
app.state.dashboard_store = dashboard_store
app.include_router(dashboard_router)
app.include_router(risk_modules_router)
app.include_router(risk_first_router)

# Enable CORS for Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("STOCKREASON_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173").split(",") if origin.strip() and origin.strip() != "*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

data_hub = StockReasonDataHub()
service = StockReasonAPIService(data_hub=data_hub)


ModelChoice = Literal["baseline", "lightgbm", "catboost", "best"]
SYMBOL_PATTERN = r"[A-Z0-9][A-Z0-9&._-]{0,31}"
_rate_lock = Lock()
_rate_windows = {}
_rate_enabled = os.getenv("STOCKREASON_RATE_LIMIT_ENABLED", "true").lower() in {"1", "true", "yes"}


@app.middleware("http")
async def request_boundary(request, call_next):
    if request.method != "OPTIONS" and request.url.path.startswith("/api/"):
        parts = request.url.path.split("/")
        if len(parts) > 3 and parts[2] == "stocks" and not re.fullmatch(SYMBOL_PATTERN, parts[3].upper()):
            return JSONResponse({"detail": "Invalid symbol"}, status_code=422)
        if _rate_enabled:
            minute = int(time.monotonic() // 60)
            peer = request.client.host if request.client else "local"
            with _rate_lock:
                if _rate_windows and next(iter(_rate_windows.values()))[0] != minute:
                    _rate_windows.clear()
                count = _rate_windows.get(peer, (minute, 0))[1]
                if count >= 600:
                    return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429,
                                        headers={"Retry-After": "60"})
                _rate_windows[peer] = minute, count + 1
    return await call_next(request)


class ForecastRequest(BaseModel):
    symbol: str
    current_price: float = Field(..., gt=0, allow_inf_nan=False)
    reference_date: Optional[str] = None
    horizon_days: int = Field(default=21, ge=1, le=126)
    features: Optional[Dict[str, float]] = None
    model_type: ModelChoice = "baseline"

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value):
        if not re.fullmatch(SYMBOL_PATTERN, value.upper()):
            raise ValueError("Invalid symbol")
        return value

    @field_validator("reference_date")
    @classmethod
    def validate_reference_date(cls, value):
        if value is not None:
            parse_observation_date(value)
        return value


@app.get("/api/health")
def health():
    try:
        status = data_hub.get_system_status()
    except (OSError, ValueError):
        return {"status": "DEGRADED", "ready": False, "unavailable_reason": "dataset_unavailable"}
    ready = not status["is_stale"] and status["artifact_integrity"] == "verified"
    return {
        "status": "HEALTHY" if ready else "DEGRADED",
        "version": app.version, "ready": ready, "artifact_integrity": status["artifact_integrity"],
        "data_as_of": status["data_as_of"], "last_refreshed": status["last_refreshed"],
        "tickers_available": status["tickers_loaded"],
    }


@app.get("/api/system/status")
def system_status():
    return data_hub.get_system_status()


@app.post("/api/forecast")
def create_forecast(req: ForecastRequest):
    try:
        return service.generate_forecast(
            symbol=req.symbol,
            current_price=req.current_price,
            features=req.features,
            reference_date=req.reference_date,
            horizon_days=req.horizon_days,
            model_type=req.model_type,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None
    except Exception as e:
        logger.exception("Forecast generation error: %s", str(e))
        raise HTTPException(status_code=500, detail="Forecast unavailable") from None


@app.get("/api/stocks/{symbol}/forecast")
def get_stock_forecast(
    symbol: str,
    price: float = Query(..., gt=0, allow_inf_nan=False),
    horizon: int = Query(default=21, ge=1, le=126),
    model_type: ModelChoice = Query(default="baseline"),
):
    try:
        return service.generate_forecast(
            symbol=symbol,
            current_price=price,
            horizon_days=horizon,
            model_type=model_type,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None
    except Exception as e:
        raise HTTPException(status_code=500, detail="Forecast unavailable") from None


# ── Market, Stock & Decision Support Endpoints ──────────────────────────────


@app.get("/api/market/universes")
def get_market_universes():
    return data_hub.get_universes()


@app.get("/api/market/overview")
def get_market_overview():
    return data_hub.get_market_overview()


@app.get("/api/stocks/{ticker}/prices")
def get_stock_prices(ticker: str, days: int = Query(default=180, ge=5, le=1500)):
    try:
        return data_hub.get_stock_prices(ticker, days=days)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None


@app.get("/api/stocks/{ticker}/sentiment")
def get_stock_sentiment(ticker: str):
    try:
        return data_hub.get_stock_sentiment(ticker)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None


@app.get("/api/stocks/{ticker}/predictions")
def get_stock_predictions(ticker: str):
    try:
        return data_hub.get_stock_predictions(ticker)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None


@app.get("/api/stocks/{ticker}/signal")
def get_stock_signal(ticker: str):
    try:
        return data_hub.get_stock_signal(ticker)
    except KeyError as e:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None


@app.get("/api/stocks/{ticker}/risk")
def get_stock_risk(ticker: str, as_of: Optional[str] = None):
    try:
        return data_hub.get_stock_risk_profile(ticker, as_of=as_of)
    except ValueError:
        raise HTTPException(status_code=422, detail="Invalid ISO date") from None
    except KeyError as e:
        raise HTTPException(status_code=404, detail="Unknown symbol") from None


@app.get("/api/signals/ranked")
def get_ranked_signals(include_all: bool = Query(default=False)):
    return data_hub.get_ranked_signals(include_all=include_all)


@app.get("/api/backtest")
def get_backtest():
    return data_hub.get_backtest()


@app.get("/api/digest/daily")
def get_daily_digest():
    return data_hub.get_daily_digest()


@app.get("/api/model/report")
def get_model_report():
    return data_hub.get_model_report()


# ── v0.14.0 Research, Benchmark & Governance Endpoints ──────────────────────


@app.get("/api/research/benchmarks")
def get_research_benchmarks():
    return data_hub.get_research_benchmarks()


@app.get("/api/research/features")
def get_research_features():
    return data_hub.get_research_features()


@app.get("/api/research/manifest")
def get_research_manifest():
    return data_hub.get_research_manifest()


@app.get("/api/research/figures/{filename}")
def get_research_figure(filename: str):
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename")
    fig_path = (RESULTS_FIGURES_DIR / safe_name).resolve()
    if not fig_path.exists() or fig_path.parent != RESULTS_FIGURES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(fig_path, media_type="image/png")
