"""Risk-first dashboard joins and compact forward-ledger views."""
from functools import lru_cache
import os
from pathlib import Path
import re
from statistics import median

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
import pandas as pd

from api.dashboard import Cohort, ROOT, DashboardUnavailable, _store, current_ranking
from api.risk_anomalies import ANOMALIES
from api.prediction_context import (
    OWNERSHIP_DELTAS, SHADOW, STOCK_EXTRAS, accepted_features, coverage_note, market_metrics, market_series,
    normalize_prices, number, prediction_rows, verified_predictions,
)
from api.risk_modules import DEFINITION, local_scores
from scripts.quant_integration.daily_risk_ledger import HORIZONS, OUTPUT, check, digest, read, under

router = APIRouter(prefix="/api/v2")
FUND_STYLE = re.compile(r"LIQUID|LIQ(?:$|[- ])|OVERNIGHT|DEBT|GILT|G[ -]?SEC|BOND|TREASURY|MONEY[ -]?MARKET")
REUSABLE_WEIGHTS = {"liquidity_regime", "liquidity_challenger", "raw_downside_floor"}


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
            if (kind := instrument(r.symbol, r.name, r.isin)) is not None}, {
        r.symbol: r.isin.startswith("INF") for r in quotes.itertuples(index=False)
        if isinstance(r.isin, str) and r.isin.startswith(("INF", "INE"))
    }


def rank_on_scale(rank, size):
    if rank is None or size is None or size < 2 or not 1 <= rank <= size:
        return None
    return 100 * (size - rank) / (size - 1)


def screener_payload(snap, rankings, funds, day, flags=None):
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
                       "is_fund": (flags or {}).get(symbol),
                       "volatility_warning": ANOMALIES.get(day, {}).get(symbol)})
    eligible_floors = [r["raw_return_floor"] for r in result if r.get("raw_return_floor") is not None
                       and not r["volatility_warning"]]
    eligible = [r for r in result if not r["volatility_warning"]
                and not r["is_fund"] and r["instrument"] is None]
    moves = [r["daily_rms_return"] for r in eligible if r.get("daily_rms_return") is not None]
    floors = [r["raw_return_floor"] for r in eligible if r.get("raw_return_floor") is not None]
    return {**snap, "rows": result, "instruments": funds,
            "summary_stats": {
                "median_daily_rms": median(moves) if moves else None,
                "median_raw_return_floor": median(floors) if floors else None,
                "severe_floor_count_lt_15pct": sum(value < -.15 for value in floors),
            },
            "median_raw_return_floor": median(eligible_floors) if eligible_floors else None,
            "hidden_liquid_debt_count": sum(funds.get(r["symbol"]) == "liquid_debt" for r in rankings),
            "all_fund_count": sum(r["symbol"] in funds for r in rankings)}


def response(day, data, sources, **lineage):
    return JSONResponse({"status": "available", "as_of": day, "source": sources,
                         "definition": DEFINITION, "data": data, **lineage}, headers={"Cache-Control": "no-store"})


def failure():
    return JSONResponse({"status": "unavailable", "as_of": None, "source": ["Local risk ledger"],
                         "definition": DEFINITION, "reason": "No verified risk receipt matches the served snapshot."},
                        status_code=503)


def loader(request):
    store = _store(request)
    m = store.verified()
    day, sha = m["as_of"], digest(store.bundle / "manifest.json")
    return store, m, day, sha, Path(os.environ.get("STOCKREASON_RISK_LEDGER", OUTPUT))


def verified_instruments(m, day):
    pointer = read(ROOT / "data/refresh/accepted/current.json")
    source = pointer["adjusted_prices"]
    return source, instruments(under(ROOT, source), m["sources"][source]["sha256"], day)


@router.get("/risk-screener")
def screener(request: Request, cohort: Cohort = "full", research: bool = False):
    try:
        store, m, day, sha, folder = loader(request)
        rankings = current_ranking(store, cohort)[1]
        snap = local_scores(folder, day, sha, {row["symbol"] for row in rankings})
        source, (funds, flags) = verified_instruments(m, day)
        payload = screener_payload(snap, rankings, funds, day, flags)
        if research:
            receipt_hash, (index, unavailable) = verified_predictions(folder, day, sha)
            if receipt_hash != snap["current_receipt_sha256"]:
                raise ValueError("Receipt changed while assembling the screener")
            payload["research"] = {
                r["symbol"]: {
                    name: bundle[name]["prediction"]
                    for name in SHADOW
                }
                for r in rankings
                for bundle, _ in [prediction_rows(r["symbol"], day, index, unavailable)]
            }
        return response(day, payload, ["Local risk ledger", source], snapshot_sha256=sha,
                        current_receipt_sha256=snap["current_receipt_sha256"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/risk-forward")
def risk_forward(request: Request):
    try:
        store, _, day, sha, folder = loader(request)
        snap = local_scores(folder, day, sha)
        status = read(folder / "forward_status.json")
        if status["snapshot_sha256"] != sha or status["current_receipt_sha256"] != snap["current_receipt_sha256"]:
            raise ValueError("Forward status moved during the request")
        return response(day, {"summary": snap["forward"], "breadth_count": snap["breadth_count"],
            "joint_risk_count": snap["joint_risk_count"], "modules": {
                name: {**module, "horizon_sessions": HORIZONS.get(name), "reusable_frozen_weights": name in REUSABLE_WEIGHTS}
                for name, module in status["modules"].items()
            }, "receipts": status["receipts"],
            "current_receipt_sha256": status["current_receipt_sha256"], "snapshot_sha256": sha,
            "snapshot_matched": True}, ["Local prospective risk ledger"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/search-index")
def search_index(request: Request):
    """Search all published listings without transferring ranking histories or risk scores."""
    try:
        store, manifest, day, sha, _ = loader(request)
        rows = current_ranking(store, "full")[1]
        try:
            source, (funds, _) = verified_instruments(manifest, day)
        except KeyError:
            source, funds = None, {}
        warnings = ANOMALIES.get(day, {})
        return response(day, [
            {**{k: r[k] for k in ("symbol", "name", "liquid", "close", "quintile")},
             "instrument": funds.get(r["symbol"]), "has_warning": r["symbol"] in warnings}
            for r in rows
        ], ["Saved rankings", *([source] if source else [])], snapshot_sha256=sha)
    except (OSError, ValueError, KeyError, TypeError, DashboardUnavailable):
        return failure()


def assert_snapshot(store, day, checksum):
    if store.verified()["as_of"] != day or store.manifest_hash != checksum:
        raise ValueError("Accepted snapshot changed")


def stock_predictions(rank, manifest, day, features, index, unavailable):
    symbol = rank["symbol"]
    values, consensus = prediction_rows(symbol, day, index, unavailable)
    feature = features.get(symbol, {})
    warning = ANOMALIES.get(day, {}).get(symbol)
    ownership = {key: number(rank.get(key)) for key in ("promoter_pct", "fii_pct")}
    dii = feature.get("dii_pct")
    institutional = feature.get("institutional_pct")
    if dii is None and institutional is not None and ownership["fii_pct"] is not None:
        delta = institutional - ownership["fii_pct"]
        dii = delta if 0 <= delta <= 100 else None
    ownership["dii_pct"] = dii
    parts = list(ownership.values())
    ownership["other_pct"] = max(0, 100-sum(parts)) if all(p is not None and 0 <= p <= 100 for p in parts) and sum(parts) <= 100.01 else None
    for key in OWNERSHIP_DELTAS:
        ownership[key] = feature.get(key)
    split_sensitive = (
        "ret_1d", "ret_5d", "ret_10d", "ret_126d",
        "excess_ret_market_1d", "excess_ret_market_21d",
        "risk_momentum_21", "risk_momentum_63",
        "rsi_14", "macd_pct", "atr_pct", "hl_spread",
        "dist_ma20", "dist_ma50", "dist_ma200", "proximity_high_252",
    )
    extras = {
        key: None if (warning and key in split_sensitive) else feature.get(key)
        for key in STOCK_EXTRAS
    }
    return {
        "symbol": symbol,
        "modules": values,
        "agreement": consensus,
        "beta_60": None if warning else feature.get("beta_60"),
        "beta_reason": warning["reason"] if warning else None,
        "ownership": ownership,
        "extras": extras,
        "volatility_warning": warning,
        "anomaly_date": warning["date"] if warning else None,
        "rank": None if warning else {k: rank[k] for k in ("rank", "size", "quintile", "percentile")},
        "research_status": {
            "market_r2": "Rejected. The calibrated skill interval includes zero.",
            "filing_activity": "Held back. The improvement gate was missed and the filing archive has timing limitations.",
            "legacy": "Historical nominal price and excess-return studies. A simple unchanged-price baseline remained competitive.",
            "beta": coverage_note("beta_60d"),
        },
    }


@router.get("/stocks/{symbol}/predictions")
def predictions(request: Request, symbol: str):
    try:
        store, manifest, day, sha, folder = loader(request)
        rank = next((r for r in current_ranking(store, "full")[1] if r["symbol"] == symbol.upper()), None)
        if rank is None:
            return JSONResponse({"reason": "Unknown symbol"}, status_code=404)
        receipt_hash, (index, unavailable) = verified_predictions(folder, day, sha)
        data = stock_predictions(rank, manifest, day, accepted_features(ROOT, manifest, day), index, unavailable)
        assert_snapshot(store, day, sha)
        return response(day, data, ["Accepted risk receipt and features"], snapshot_sha256=sha,
                        current_receipt_sha256=receipt_hash)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/compare")
def compare_stocks(request: Request, symbols: str, cohort: Cohort = "full"):
    names = list(dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip()))
    if not 1 <= len(names) <= 4 or any(not re.fullmatch(r"[A-Z0-9&._-]{1,32}", x) for x in names):
        return JSONResponse({"reason": "Provide one to four unique stock symbols."}, status_code=422)
    try:
        store, manifest, day, sha, folder = loader(request)
        full = {r["symbol"]: r for r in current_ranking(store, "full")[1] if r["symbol"] in names}
        selected = {r["symbol"]: r for r in current_ranking(store, cohort)[1] if r["symbol"] in full}
        if set(names) != set(full):
            return JSONResponse({"reason": "Unknown stock symbol."}, status_code=404)
        receipt_hash, (index, unavailable) = verified_predictions(folder, day, sha)
        features = accepted_features(ROOT, manifest, day)
        output = []
        for symbol in names:
            scope = cohort if symbol in selected else "full"
            row = selected.get(symbol, full[symbol])
            data = stock_predictions(row, manifest, day, features, index, unavailable)
            prices, history = store.series(symbol, scope)
            when = data["anomaly_date"]
            output.append({
                **data, "name": row.get("name"), "close": row.get("close"), "cohort": scope,
                "normalized_prices": normalize_prices(prices),
                "rank_history": [point for point in history if not when or point["date"] < when],
                "peers": {k: v for k, v in row.items() if k.endswith("_percentile")
                          and not (when and k.startswith(("vol_", "ret_")))},
            })
        assert_snapshot(store, day, sha)
        return response(day, output, ["Accepted risk receipt and stock history"], snapshot_sha256=sha,
                        current_receipt_sha256=receipt_hash)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/watchlist-analytics")
def watchlist_analytics(request: Request, symbols: str, cohort: Cohort = "full", points: int = 260):
    names = list(dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip()))
    if not 1 <= len(names) <= 100 or any(not re.fullmatch(r"[A-Z0-9&._-]{1,32}", x) for x in names):
        return JSONResponse({"reason": "Provide one to one hundred valid stock symbols."}, status_code=422)
    points = max(1, min(points, 800))
    try:
        store, manifest, day, sha, folder = loader(request)
        full = {r["symbol"]: r for r in current_ranking(store, "full")[1] if r["symbol"] in names}
        selected = {r["symbol"]: r for r in current_ranking(store, cohort)[1] if r["symbol"] in full}
        receipt_hash, (index, unavailable) = verified_predictions(folder, day, sha)
        features = accepted_features(ROOT, manifest, day)
        items = []
        missing = []
        for symbol in names:
            if symbol not in full:
                missing.append(symbol)
                continue
            scope = cohort if symbol in selected else "full"
            row = selected.get(symbol, full[symbol])
            data = stock_predictions(row, manifest, day, features, index, unavailable)
            prices, history = store.series(symbol, scope)
            items.append({
                **data,
                "name": row.get("name"),
                "close": row.get("close"),
                "cohort": scope,
                "ranked_summary": {
                    k: row.get(k)
                    for k in (
                        "rank", "prior_rank", "rank_change", "size", "percentile", "quintile",
                        "ret_21d", "ret_63d", "vol_20d", "vol_60d", "delivery_pct", "turnover_value", "close_date",
                    )
                },
                "prices": prices[-points:],
                "rank_history": history,
            })
        assert_snapshot(store, day, sha)
        return response(
            day,
            {"items": items, "missing": missing},
            ["Accepted risk receipt and stock history"],
            snapshot_sha256=sha,
            current_receipt_sha256=receipt_hash,
        )
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/market-pulse")
def market_pulse(request: Request, cohort: Cohort = "full"):
    try:
        store, manifest, day, sha, folder = loader(request)
        features = accepted_features(ROOT, manifest, day)
        ranks = current_ranking(store, cohort)[1]
        _, (funds, _) = verified_instruments(manifest, day)
        receipt_hash, (index, unavailable) = verified_predictions(folder, day, sha)
        rows = []
        for rank in ranks:
            symbol = rank["symbol"]
            if symbol in funds:
                continue
            bundle, _ = prediction_rows(symbol, day, index, unavailable)
            anomaly = ANOMALIES.get(day, {}).get(symbol)
            swings = bundle["pairwise_risk_ranking"]["prediction"]
            recent = number(rank.get("vol_20d"))
            rows.append({
                "symbol": symbol, "name": rank.get("name"), "close": rank.get("close"), "quintile": rank.get("quintile") if not anomaly else None,
                "rank_change": None if anomaly else number(rank.get("rank_change")),
                "ret_21d": None if anomaly else number(rank.get("ret_21d")),
                "ret_63d": None if anomaly else number(rank.get("ret_63d")),
                "volatility_delta": swings - recent / (252 ** .5) if swings is not None and recent is not None else None,
                "volume_ratio": index["delivery_churn"][1].get(symbol, {}).get("volume_ratio") if "delivery_churn" in index else None,
                "breakout": bundle["delivery_churn"]["breakout_watch"],
                "gap_1d": bundle["gap_1d"]["prediction"], "gap_21d": bundle["gap_21d"]["prediction"],
            })
        def movers(key, direction, positive_only=False, selected=rows):
            valid = [r for r in selected if r[key] is not None and
                     (not positive_only or r[key] * direction > 0)]
            return [{"symbol": r["symbol"], "name": r["name"], "value": r[key]} for r in
                    sorted(valid, key=lambda r: (-direction*r[key], r["symbol"]))[:8]]
        data = {"macro": market_metrics(ROOT, manifest, day, features), "movers": {
            "rank_up": movers("rank_change", 1, True), "rank_down": movers("rank_change", -1, True),
            "momentum_up": movers("ret_21d", 1, True), "momentum_down": movers("ret_21d", -1, True),
            "momentum3_up": movers("ret_63d", 1, True), "momentum3_down": movers("ret_63d", -1, True),
            "heating": movers("volatility_delta", 1, True), "cooling": movers("volatility_delta", -1, True),
            "volume": movers("volume_ratio", 1, selected=[r for r in rows if r["breakout"]]),
            "gap_1d": movers("gap_1d", 1), "gap_21d": movers("gap_21d", 1),
        }}
        assert_snapshot(store, day, sha)
        return response(day, data, ["Accepted market features and risk receipt"], snapshot_sha256=sha,
                        current_receipt_sha256=receipt_hash)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/benchmark/nifty50")
def benchmark_nifty50(request: Request):
    try:
        store, manifest, day, sha, _ = loader(request)
        series = market_series(ROOT, manifest, day)
        assert_snapshot(store, day, sha)
        return response(day, {"series": series}, ["Accepted index history"], snapshot_sha256=sha)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()
