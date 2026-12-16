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
RELEASE_MANIFEST_PATH = ROOT / "models/releases/v0.14.1-rc1/release_manifest.json"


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
    source = m["refresh"]["adjusted_prices"]
    return source, instruments(under(ROOT, source), m["sources"][source]["sha256"], day)


@router.get("/risk-screener")
def screener(request: Request, cohort: Cohort = "full", research: bool = False):
    from api.rc_snapshot import prediction, source
    try:
        metadata, day, store, same_day, _, rows, features, snapshot = _rc_context(request, cohort)
        funds, flags = verified_instruments(store.verified(), day)[1] if same_day else ({}, {})
        ranked = [row for row in rows.values() if row.get("rank") is not None]
        frame = snapshot[2]
        risk_scores = frame.loc[frame.symbol.isin(rows), "overall_volatility"].dropna()
        volatility_ranks = risk_scores.rank(method="min").astype(int).to_dict()
        result = []
        research_rows = {}
        for rank in ranked:
            symbol = rank["symbol"]
            item = prediction(symbol, snapshot)
            feature = features.get(symbol, {})
            modules = _rc_modules(item, rank, feature)
            vol_rank = volatility_ranks.get(symbol)
            result.append({
                **rank, "return_rank": rank["rank"],
                "daily_rms_return": modules["pairwise_risk_ranking"]["prediction"],
                "overnight_volatility": modules["volatility_yz"]["prediction"],
                "liquidity_probability": modules["liquidity_regime"]["prediction"],
                "settlement_delivery_probability": modules["delivery_churn"]["prediction"],
                "raw_return_floor": modules["raw_downside_floor"]["prediction"],
                "volatility_rank": vol_rank,
                "volatility_percentile": 100 * vol_rank / len(risk_scores) if vol_rank is not None else None,
                "volume_ratio": feature.get("vol_ratio_20d"),
                "breakout_watch": modules["delivery_churn"]["breakout_watch"],
                "missing_lookback": vol_rank is None,
                "instrument": funds.get(symbol), "is_fund": flags.get(symbol),
                "volatility_warning": ANOMALIES.get(day, {}).get(symbol),
            })
            if research:
                research_rows[symbol] = {key: modules[key]["prediction"] for key in SHADOW}
        eligible = [row for row in result if not row["is_fund"] and not row["volatility_warning"]]
        moves = [row["daily_rms_return"] for row in eligible if row["daily_rms_return"] is not None]
        floors = [row["raw_return_floor"] for row in eligible if row["raw_return_floor"] is not None]
        stats = {
            "median_daily_rms": median(moves) if moves else None,
            "median_raw_return_floor": median(floors) if floors else None,
            "severe_floor_count_lt_15pct": sum(value < -.15 for value in floors),
        }
        data = {"rows": result, "research": research_rows if research else None,
                "summary_stats": stats, "median_raw_return_floor": stats["median_raw_return_floor"],
                "hidden_liquid_debt_count": sum(row["instrument"] == "liquid_debt" for row in result),
                "all_fund_count": sum(row["is_fund"] is True for row in result),
                "breadth_count": len(result), "joint_risk_count": sum(
                    row["daily_rms_return"] is not None and row["raw_return_floor"] is not None for row in result),
                "lookback_count": len(risk_scores), "instruments": funds,
                "forward": {"first_receipt_at_ist": None, "sessions_matured": 0,
                            "horizon_sessions": 21, "non_overlapping_matured_windows": 0,
                            "minimum_windows_for_review": 6, "available_through": day}}
        return _rc_envelope(metadata, data, [source(metadata)])
    except (OSError, ValueError, KeyError, DashboardUnavailable):
        return failure()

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


@router.get("/engines")
def six_engines():
    """Return the approved five-domain, six-engine release architecture and prospective gate status."""
    manifest = read(RELEASE_MANIFEST_PATH)
    return JSONResponse(
        {
            "status": "available",
            "release_version": manifest["release_version"],
            "release_status": manifest["status"],
            "prospective_windows_matured": manifest["prospective_windows_matured"],
            "prospective_windows_required": manifest["prospective_windows_required"],
            "domains": manifest["domains"],
            "engines": {
                eid: {
                    "engine_id": spec["engine_id"],
                    "domain_id": spec["domain_id"],
                    "domain_label": spec["domain_label"],
                    "engine_label": spec["engine_label"],
                    "horizon_sessions": spec["horizon_sessions"],
                    "output_units": spec["output_units"],
                    "target_definition": spec["target_definition"],
                    "model_version": spec["model_version"],
                    "num_features": spec["num_features"],
                    "sha256": spec["sha256"],
                }
                for eid, spec in manifest["engines"].items()
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/risk-forward")
def risk_forward(request: Request):
    from api.rc_snapshot import load, source
    try:
        metadata, _, _ = load()
        data = {'summary': {'first_receipt_at_ist': None, 'sessions_matured': 0,
                            'horizon_sessions': 21, 'non_overlapping_matured_windows': 0,
                            'minimum_windows_for_review': 6,
                            'available_through': metadata['market_date']},
                'breadth_count': metadata['engine_eligibility']['return_ranking_v1'],
                'joint_risk_count': metadata['eligible_securities'],
                'modules': {}, 'receipts': [], 'current_receipt_sha256': None,
                'snapshot_sha256': metadata['predictions_sha256'],
                'snapshot_matched': True,
                'qualification': 'release_candidate_prospective_pending'}
        return JSONResponse({'status': 'available', 'as_of': metadata['market_date'],
                             'snapshot_sha256': metadata['predictions_sha256'],
                             'source': [source(metadata, 'run_metadata.json')],
                             'definition': DEFINITION, 'data': data},
                            headers={'Cache-Control': 'no-store'})
    except (OSError, ValueError, KeyError):
        return failure()

    try:
        store, _, day, sha, folder = loader(request)
        snap = local_scores(folder, day, sha)
        status = read(folder / "forward_status.json")
        if status["snapshot_sha256"] != sha or status["current_receipt_sha256"] != snap["current_receipt_sha256"]:
            raise ValueError("Forward status moved during the request")
        return response(day, {"summary": snap["forward"], "breadth_count": snap["breadth_count"],
            "joint_risk_count": snap["joint_risk_count"], "modules": {
                name: {**module, "horizon_sessions": HORIZONS.get(name)}
                for name, module in status["modules"].items()
            }, "receipts": status["receipts"],
            "current_receipt_sha256": status["current_receipt_sha256"], "snapshot_sha256": sha,
            "snapshot_matched": True}, ["Local prospective risk ledger"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/search-index")
def search_index(request: Request):
    """Search all published listings without transferring ranking histories or risk scores."""
    from api.rc_snapshot import source
    try:
        metadata, day, store, same_day, rows, _, _, snapshot = _rc_context(request, "full")
        funds = verified_instruments(store.verified(), day)[1][0] if same_day else {}
        warnings = ANOMALIES.get(day, {})
        data = [
            {"symbol": symbol, "name": rows[symbol].get("name"),
             "liquid": bool(entry.liquid), "close": rows[symbol].get("close"),
             "quintile": rows[symbol].get("quintile", 0),
             "instrument": funds.get(symbol), "has_warning": symbol in warnings}
            for symbol, entry in snapshot[2].iterrows()
        ]
        return _rc_envelope(metadata, data, [source(metadata)])
    except (OSError, ValueError, KeyError, DashboardUnavailable):
        return failure()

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
    }


_RC_ENGINE_MAPPING = {
    "pairwise_risk_ranking": "overall_volatility_v1",
    "volatility_yz": "overnight_volatility_v1",
    "liquidity_regime": "liquidity_risk_v1",
    "delivery_churn": "settlement_delivery_v1",
    "raw_downside_floor": "downside_floor_v1",
    "return_ranking": "return_ranking_v1",
}


def _volume_alert(ratio, probability):
    if ratio is None or probability is None:
        return None
    return ratio >= 2 and probability < .5


def _rc_modules(item, row, feature):
    modules = {}
    for alias, engine in _RC_ENGINE_MAPPING.items():
        entry = item["engines"][engine]
        modules[alias] = {
            "status": entry["status"],
            "reason": None if entry["value"] is not None else "No eligible saved score for this listing.",
            "prediction": entry["value"],
            "baselines": {},
            "threshold": entry["event_threshold_pct"],
            "horizon_sessions": entry["horizon_sessions"],
            "breakout_watch": None,
            "unit": entry["unit"],
            "artifact_sha256": entry["artifact_sha256"],
        }
    vol60 = number(row.get("vol_60d"))
    if vol60 is not None:
        modules["pairwise_risk_ranking"]["baselines"]["vol60"] = vol60 / (252 ** .5)
    ratio = feature.get("vol_ratio_20d")
    delivery = modules["delivery_churn"]
    delivery["breakout_watch"] = _volume_alert(ratio, delivery["prediction"])
    return modules


def _rc_envelope(metadata, data, sources):
    return JSONResponse(
        {
            "status": "available",
            "as_of": metadata["market_date"],
            "snapshot_id": metadata["snapshot_id"],
            "snapshot_sha256": metadata["predictions_sha256"],
            "release_version": metadata["model_release_version"],
            "qualification": "release_candidate_prospective_pending",
            "current_receipt_sha256": None,
            "source": sources,
            "definition": DEFINITION,
            "data": data,
        },
        headers={"Cache-Control": "no-store"},
    )


def _rc_ownership_and_extras(row, features, symbol, warning):
    ownership = {key: number(row.get(key)) for key in ("promoter_pct", "fii_pct")}
    feature = features.get(symbol, {})
    dii = feature.get("dii_pct")
    institutional = feature.get("institutional_pct")
    if dii is None and institutional is not None and ownership["fii_pct"] is not None:
        delta = institutional - ownership["fii_pct"]
        dii = delta if 0 <= delta <= 100 else None
    ownership["dii_pct"] = dii
    parts = list(ownership.values())
    ownership["other_pct"] = (
        max(0, 100 - sum(parts))
        if all(p is not None and 0 <= p <= 100 for p in parts) and sum(parts) <= 100.01
        else None
    )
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
    return ownership, extras


@router.get("/stocks/{symbol}/predictions")
def predictions(request: Request, symbol: str):
    from api.rc_snapshot import prediction, source
    try:
        metadata, day, _, _, rows, _, features, snapshot = _rc_context(request, "full")
        item = prediction(symbol, snapshot)
        if item is None:
            return JSONResponse({"reason": "Unknown symbol"}, status_code=404)
        symbol = item["symbol"]
        row = rows[symbol]
        warning = ANOMALIES.get(day, {}).get(symbol)
        ownership, extras = _rc_ownership_and_extras(row, features, symbol, warning)
        rank = {k: row[k] for k in ("rank", "size", "quintile", "percentile")} if row.get("rank") is not None else None
        data = {"symbol": symbol, "modules": _rc_modules(item, row, features.get(symbol, {})), "engines": item["engines"],
                "agreement": None, "ownership": ownership, "extras": extras,
                "volatility_warning": warning, "anomaly_date": warning["date"] if warning else None, "rank": rank}
        return _rc_envelope(metadata, data, [source(metadata)])
    except (OSError, ValueError, KeyError, DashboardUnavailable):
        return failure()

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


def _rc_context(request, cohort):
    from api.rc_snapshot import load, market_context, ranking_rows
    snapshot = load()
    metadata, _, frame = snapshot
    day = metadata["market_date"]
    store = _store(request)
    manifest = store.verified()
    same_day = manifest["as_of"] == day
    descriptive_fields = (
        "name", "close", "close_date", "ret_21d", "ret_63d", "vol_20d", "vol_60d",
        "delivery_pct", "turnover_value", "promoter_pct", "fii_pct",
        "turnover_percentile", "ret_21d_percentile", "ret_63d_percentile", "vol_20d_percentile",
        "vol_60d_percentile", "delivery_pct_percentile", "promoter_pct_percentile", "fii_pct_percentile",
    )
    descriptions = {
        row["symbol"]: {key: row.get(key) for key in descriptive_fields}
        for row in current_ranking(store, "full")[1]
    } if same_day else {}
    quotes = market_context(day, descriptions)
    features = accepted_features(ROOT, manifest, day) if same_day else {}
    full_rows = {symbol: quotes.get(symbol, {}) for symbol in frame.index}
    full_rows.update({r["symbol"]: r for r in ranking_rows("full", descriptions, snapshot)})
    if cohort == "full":
        selected_rows = full_rows
    else:
        selected_rows = {symbol: quotes.get(symbol, {}) for symbol in frame.index[frame.liquid]}
        selected_rows.update({r["symbol"]: r for r in ranking_rows(cohort, descriptions, snapshot)})
    return metadata, day, store, same_day, full_rows, selected_rows, features, snapshot


def _rc_stock_entry(day, store, full_rows, selected_rows, features, symbol, cohort, item):
    from api.rc_snapshot import price_history
    scope = cohort if symbol in selected_rows else "full"
    row = selected_rows.get(symbol) or full_rows.get(symbol, {})
    warning = ANOMALIES.get(day, {}).get(symbol)
    ownership, extras = _rc_ownership_and_extras(row, features, symbol, warning)
    archive_prices, _ = store.series(symbol, scope)
    prices = [p for p in archive_prices if p["date"] <= day] or price_history(symbol, day)
    rank = {key: row[key] for key in ("rank", "size", "quintile", "percentile")} if row.get("rank") is not None else None
    history = [{"date": day, **rank}] if rank else []
    entry = {
        "symbol": symbol,
        "modules": _rc_modules(item, row, features.get(symbol, {})),
        "engines": item["engines"],
        "agreement": None,
        "beta_60": None if warning else features.get(symbol, {}).get("beta_60"),
        "beta_reason": warning["reason"] if warning else None,
        "ownership": ownership,
        "extras": extras,
        "volatility_warning": warning,
        "anomaly_date": warning["date"] if warning else None,
        "rank": rank,
        "name": row.get("name"),
        "close": row.get("close"),
        "cohort": scope,
    }
    return entry, row, prices, history, warning


@router.get("/compare")
def compare_stocks(request: Request, symbols: str, cohort: Cohort = "full"):
    from api.rc_snapshot import prediction, source
    names = list(dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip()))
    if not 1 <= len(names) <= 4 or any(not re.fullmatch(r"[A-Z0-9&._-]{1,32}", x) for x in names):
        return JSONResponse({"reason": "Provide one to four unique stock symbols."}, status_code=422)
    try:
        metadata, day, store, _, full_rows, selected_rows, features, snapshot = _rc_context(request, cohort)
        items = {symbol: prediction(symbol, snapshot) for symbol in names}
        if any(v is None for v in items.values()):
            return JSONResponse({"reason": "Unknown stock symbol."}, status_code=404)
        output = []
        for symbol in names:
            entry, row, prices, history, warning = _rc_stock_entry(
                day, store, full_rows, selected_rows, features, symbol, cohort, items[symbol]
            )
            output.append({
                **entry,
                "activity": {
                    "ret_21d": None if warning else row.get("ret_21d"),
                    "ret_63d": None if warning else row.get("ret_63d"),
                    "vol_20d": None if warning else row.get("vol_20d"),
                    "turnover_value": row.get("turnover_value"),
                    "volume_ratio": features.get(symbol, {}).get("vol_ratio_20d"),
                },
                "normalized_prices": normalize_prices(prices),
                "rank_history": [point for point in history if not warning or point["date"] < warning["date"]],
                "peers": {
                    k: v for k, v in row.items()
                    if k.endswith("_percentile") and not (warning and k.startswith(("vol_", "ret_")))
                },
            })
        return _rc_envelope(metadata, output, [source(metadata)])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/watchlist-analytics")
def watchlist_analytics(request: Request, symbols: str, cohort: Cohort = "full", points: int = 260):
    from api.rc_snapshot import prediction, source
    names = list(dict.fromkeys(x.strip().upper() for x in symbols.split(",") if x.strip()))
    if not 1 <= len(names) <= 100 or any(not re.fullmatch(r"[A-Z0-9&._-]{1,32}", x) for x in names):
        return JSONResponse({"reason": "Provide one to one hundred valid stock symbols."}, status_code=422)
    points = max(1, min(points, 800))
    try:
        metadata, day, store, _, full_rows, selected_rows, features, snapshot = _rc_context(request, cohort)
        volatility = snapshot[2]["overall_volatility"].rank(method="min", pct=True) * 100
        items = []
        missing = []
        for symbol in names:
            item = prediction(symbol, snapshot)
            if item is None:
                missing.append(symbol)
                continue
            entry, row, prices, history, _ = _rc_stock_entry(
                day, store, full_rows, selected_rows, features, symbol, cohort, item
            )
            items.append({
                **entry,
                "volatility_percentile": number(volatility.get(symbol)),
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
        return _rc_envelope(
            metadata,
            {"items": items, "missing": missing},
            [source(metadata)],
        )
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/market-pulse")
def market_pulse(request: Request, cohort: Cohort = "full"):
    from api.rc_snapshot import source, value
    try:
        metadata, day, store, same_day, _, ranks, features, snapshot = _rc_context(request, cohort)
        manifest = store.verified()
        frame = snapshot[2]
        funds = verified_instruments(manifest, day)[1][0] if same_day else {}
        rows = []
        for symbol, rank in ranks.items():
            if symbol in funds or rank.get("rank") is None:
                continue
            swings = value(frame.loc[symbol], "overall_volatility") if symbol in frame.index else None
            anomaly = ANOMALIES.get(day, {}).get(symbol)
            recent = number(rank.get("vol_20d"))
            volume_ratio = features.get(symbol, {}).get("vol_ratio_20d")
            delivery = value(frame.loc[symbol], "settlement_delivery") if symbol in frame.index else None
            rows.append({
                "symbol": symbol, "name": rank.get("name"), "close": rank.get("close"),
                "quintile": rank.get("quintile") if not anomaly else None,
                "rank_change": None if anomaly else number(rank.get("rank_change")),
                "ret_21d": None if anomaly else number(rank.get("ret_21d")),
                "ret_63d": None if anomaly else number(rank.get("ret_63d")),
                "volatility_delta": swings - recent / (252 ** .5) if swings is not None and recent is not None else None,
                "volume_ratio": None if anomaly else volume_ratio,
                "breakout": not anomaly and _volume_alert(volume_ratio, delivery),
            })
        def movers(key, direction, positive_only=False, selected=rows):
            valid = [r for r in selected if r[key] is not None and
                     (not positive_only or r[key] * direction > 0)]
            return [{"symbol": r["symbol"], "name": r["name"], "value": r[key]} for r in
                    sorted(valid, key=lambda r: (-direction*r[key], r["symbol"]))[:8]]
        leaders = sorted(
            (r for r in ranks.values() if r.get("rank") is not None and r["symbol"] not in funds
             and not ANOMALIES.get(day, {}).get(r["symbol"])),
            key=lambda r: r["rank"],
        )[:8]
        data = {"macro": market_metrics(ROOT, manifest, day, features), "movers": {
            "rank_leaders": [{"symbol": r["symbol"], "name": r["name"], "value": r["rank"]} for r in leaders],
            "rank_up": movers("rank_change", 1, True), "rank_down": movers("rank_change", -1, True),
            "momentum_up": movers("ret_21d", 1, True), "momentum_down": movers("ret_21d", -1, True),
            "momentum3_up": movers("ret_63d", 1, True), "momentum3_down": movers("ret_63d", -1, True),
            "heating": movers("volatility_delta", 1, True), "cooling": movers("volatility_delta", -1, True),
            "volume": movers("volume_ratio", 1, selected=[r for r in rows if r["breakout"]]),
        }}
        return _rc_envelope(metadata, data, [source(metadata)])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()


@router.get("/benchmark/nifty50")
def benchmark_nifty50(request: Request):
    from api.rc_snapshot import load, source
    try:
        metadata, _, _ = load()
        store, manifest, day, sha, _ = loader(request)
        series = market_series(ROOT, manifest, min(day, metadata["market_date"]))
        assert_snapshot(store, day, sha)
        return _rc_envelope(metadata, {"series": series}, ["Accepted index history"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return failure()
