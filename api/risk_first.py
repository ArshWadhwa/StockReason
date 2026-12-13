"""Risk-first dashboard joins and compact forward-ledger views."""
from functools import lru_cache
import os
from pathlib import Path
import re

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
import pandas as pd

from api.dashboard import Cohort, ROOT, DashboardUnavailable, _store, current_ranking
from api.risk_modules import DEFINITION, local_scores
from scripts.quant_integration.daily_risk_ledger import OUTPUT, check, digest, read, under

router = APIRouter(prefix="/api/v2")
FUND_STYLE = re.compile(r"LIQUID|LIQ(?:$|[- ])|OVERNIGHT|DEBT|GILT|G[ -]?SEC|BOND|TREASURY|MONEY[ -]?MARKET")
ANOMALIES = {
    "2026-12-11": {"INTERARCH": {
        "date": "2026-11-25", "action_date": "2026-11-30",
        "reason": "The frozen input links a split-adjusted close to a pre-adjustment close. The resulting spike contaminates realized and modelled volatility. The ranked input and saved model output are retained.",
    }},
}


def instrument(symbol, name, isin):
    if not isinstance(isin, str) or not isin.startswith("INF"):
        return None
    return "liquid_debt" if FUND_STYLE.search(f"{symbol} {name or ''}".upper()) else "fund"


@lru_cache(maxsize=4)
def instruments(path, sha, day):
    file = check(path, sha)
    quotes = pd.read_parquet(file, columns=["symbol", "name", "isin"],
                             filters=[("series", "==", "EQ"), ("date", "==", pd.Timestamp(day))])
    if quotes.symbol.duplicated().any():
        raise ValueError("Duplicate verified instrument observations")
    return {r.symbol: kind for r in quotes.itertuples(index=False)
            if (kind := instrument(r.symbol, r.name, r.isin)) is not None}


def rank_on_scale(rank, size):
    if rank is None or size is None or size < 2 or not 1 <= rank <= size:
        return None
    return 100 * (size - rank) / (size - 1)


def screener_payload(snap, rankings, funds, day):
    risks = {row["symbol"]: row for row in snap["rows"]}
    result = []
    for rank in rankings:
        symbol = rank["symbol"]
        risk = risks.get(symbol)
        if risk is None:
            continue
        vol = rank_on_scale(risk["volatility_rank"], snap["volatility_rank_size"])
        result.append({**risk, "name": rank["name"], "return_rank": rank["rank"], "quintile": rank["quintile"],
                       "volatility_percentile": vol, "instrument": funds.get(symbol),
                       "volatility_warning": ANOMALIES.get(day, {}).get(symbol)})
    return {**snap, "rows": result, "instruments": funds}


def response(day, data, sources):
    return JSONResponse({"status": "available", "as_of": day, "source": sources,
                         "definition": DEFINITION, "data": data}, headers={"Cache-Control": "no-store"})


def failure():
    return JSONResponse({"status": "unavailable", "as_of": None, "source": ["Local risk ledger"],
                         "definition": DEFINITION, "reason": "No verified risk receipt matches the served snapshot."},
                        status_code=503)


def loader(request):
    store = _store(request)
    m = store.verified()
    day, sha = m["as_of"], digest(store.bundle / "manifest.json")
    return store, m, day, sha, Path(os.environ.get("STOCKREASON_RISK_LEDGER", OUTPUT))


@router.get("/risk-screener")
def screener(request: Request, cohort: Cohort = "full"):
    try:
        store, m, day, sha, folder = loader(request)
        rankings = current_ranking(store, cohort)[1]
        snap = local_scores(folder, day, sha, {row["symbol"] for row in rankings})
        pointer = read(ROOT / "data/refresh/accepted/current.json")
        source = pointer["adjusted_prices"]
        funds = instruments(under(ROOT, source), m["sources"][source]["sha256"], day)
        return response(day, screener_payload(snap, rankings, funds, day), ["Local risk ledger", source])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/risk-forward")
def risk_forward(request: Request):
    try:
        store, _, day, sha, folder = loader(request)
        snap = local_scores(folder, day, sha)
        status = read(folder / "forward_status.json")
        if status["snapshot_sha256"] != sha:
            raise ValueError("Forward status moved during the request")
        return response(day, {"summary": snap["forward"], "breadth_count": snap["breadth_count"],
            "joint_risk_count": snap["joint_risk_count"], "modules": status["modules"],
            "receipts": status["receipts"]}, ["Local prospective risk ledger"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()
