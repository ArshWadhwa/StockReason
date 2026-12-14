"""Read-only projections of the accepted receipt and point-in-time features."""
from functools import lru_cache
from math import isfinite

import pandas as pd
import pyarrow.parquet as pq

from api.risk_anomalies import ANOMALIES
from scripts.quant_integration.daily_risk_ledger import HORIZONS, PRODUCTION, check, read, under

SHADOW = tuple(name for name in HORIZONS if name not in PRODUCTION and not name.startswith("beta_"))
PROBABILITY = {"delivery_churn", "liquidity_regime", "liquidity_challenger", "gap_1d", "gap_21d"}
RANGE_INPUTS = {
    "pairwise_risk_ranking": "volatility",
    "volatility_huber_range": "volatility",
    "volatility_yz": "volatility",
    "raw_downside_floor": "downside_floor",
    "liquidity_regime": "liquidity",
    "liquidity_challenger": "liquidity",
}
FEATURES = ("beta_60", "dii_pct", "institutional_pct", "nifty50_ret_1d", "nifty50_ret_5d",
            "nifty50_ret_21d", "nifty50_vol_20d", "india_vix_level", "india_vix_change_5d",
            "market_breadth_pct_up")
OWNERSHIP_DELTAS = ("promoter_change_qoq", "fii_change_qoq", "dii_change_qoq")
STOCK_EXTRAS = (
    "ret_1d", "ret_5d", "ret_10d", "ret_126d",
    "excess_ret_market_1d", "excess_ret_market_21d",
    "risk_momentum_21", "risk_momentum_63",
    "rsi_14", "macd_pct", "atr_pct", "hl_spread",
    "dist_ma20", "dist_ma50", "dist_ma200", "proximity_high_252",
    "amihud_illiquidity", "abnormal_delivery_ratio", "delivery_pct_spread", "turnover_ratio_20d",
    "is_trading_resumption", "is_prolonged_suspension",
    "promoter_change_yoy", "institutional_change_qoq", "public_pct", "public_change_qoq", "smart_money_delta",
)


def number(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value):
        return float(value)
    return None


@lru_cache(maxsize=3)
def receipt_index(path, expected_hash, day, snapshot):
    receipt = read(check(path, expected_hash))
    if receipt["snapshot_date"] != day or receipt["snapshot_sha256"] != snapshot:
        raise ValueError("Receipt and snapshot disagree")
    index = {}
    for name, item in receipt["modules"].items():
        if name not in HORIZONS:
            continue
        rows = item["rows"]
        by_symbol = {}
        for row in rows:
            symbol, value = row["symbol"], number(row["prediction"])
            if not isinstance(symbol, str) or symbol in by_symbol or value is None:
                raise ValueError("Invalid prediction row")
            if name in PROBABILITY and not 0 <= value <= 1:
                raise ValueError("Probability outside its domain")
            baselines = row.get("baselines", {})
            if any(v is not None and number(v) is None for v in baselines.values()):
                raise ValueError("Invalid baseline")
            by_symbol[symbol] = row
        index[name] = (item, by_symbol)
    return index, receipt["unavailable"]


def verified_predictions(folder, day, snapshot):
    pointer = folder / "forward_status.json"
    status = read(pointer)
    if status["available_through"] != day or status["snapshot_sha256"] != snapshot:
        raise ValueError("Risk receipt is not aligned")
    receipt_hash = status["current_receipt_sha256"]
    path = folder / "receipts" / f"{day}.json"
    # Recheck even on an index cache hit.
    check(path, receipt_hash)
    result = receipt_index(path, receipt_hash, day, snapshot)
    after = read(pointer)
    if any(after[k] != status[k] for k in ("available_through", "snapshot_sha256", "current_receipt_sha256")):
        raise ValueError("Receipt changed during verification")
    return receipt_hash, result


def prediction_rows(symbol, day, index, unavailable):
    warning = ANOMALIES.get(day, {}).get(symbol)
    affected = set(warning.get("affected_modules", ())) if warning else set()
    values = {}
    for name, horizon in HORIZONS.items():
        module, rows = index.get(name, ({}, {}))
        row = rows.get(symbol)
        flagged = RANGE_INPUTS.get(name) in affected
        reason = (warning["reason"] if flagged else unavailable.get(name) or "No eligible saved score for this listing.") if flagged or not row else None
        values[name] = {
            "status": "under_review" if flagged else "available" if row else "unavailable",
            "reason": reason,
            "horizon_sessions": horizon,
            "prediction": row["prediction"] if row and not flagged else None,
            "baselines": row.get("baselines", {}) if row and not flagged else {},
            "threshold": module.get("threshold"),
            "breakout_watch": row.get("breakout_watch") if row and not flagged else None,
        }
    def agreement(names, tolerance):
        observed = [values[n]["prediction"] for n in names]
        if any(v is None for v in observed):
            return None
        spread = max(observed)-min(observed)
        return {"spread": spread, "level": "close" if spread <= tolerance else "divergent", "tolerance": tolerance}
    return values, {
        "volatility": agreement(("pairwise_risk_ranking", "volatility_huber_range", "volatility_yz"), .005),
        "liquidity": agreement(("liquidity_regime", "liquidity_challenger"), .10),
    }


@lru_cache(maxsize=3)
def feature_rows(path, checksum, day):
    file = check(path, checksum)
    schema = set(pq.ParquetFile(file).schema_arrow.names)
    requested = FEATURES + OWNERSHIP_DELTAS + STOCK_EXTRAS
    cols = [key for key in requested if key in schema]
    records = pd.read_parquet(file, columns=["symbol", *cols],
                              filters=[("date", "==", pd.Timestamp(day))]).to_dict("records")
    if len({r["symbol"] for r in records}) != len(records):
        raise ValueError("Duplicate feature observations")
    return {r["symbol"]: {k: number(r.get(k)) for k in requested} for r in records}


def accepted_features(root, manifest, day):
    source = manifest.get("refresh", {}).get("features")
    if not source:
        return {}
    return feature_rows(under(root, source), manifest["sources"][source]["sha256"], day)


def _nifty_file(root, manifest):
    for name, record in manifest["sources"].items():
        if not name.endswith("/sources/provenance.json"):
            continue
        path = check(under(root, name), record["sha256"])
        key = "indices/NIFTY_50.parquet"
        reference = read(path)["files"].get(key)
        if reference:
            file = check(under(path.parent, key), reference["sha256"])
            if {"Date", "Close"} <= set(pq.ParquetFile(file).schema_arrow.names):
                return file, reference["sha256"]
    return None, None


@lru_cache(maxsize=2)
def _nifty_series(file, checksum, day, limit=1000):
    check(file, checksum)
    table = pd.read_parquet(file, columns=["Date", "Close"])
    if "Date" not in table.columns:
        table = table.reset_index()
    table = table.assign(Date=pd.to_datetime(table["Date"], errors="coerce"))
    table = table.dropna(subset=["Date"])
    if day:
        table = table[table["Date"] <= pd.Timestamp(day)]
    table = table.sort_values("Date")
    if limit:
        table = table.iloc[-limit:]
    series = []
    for row in table.itertuples(index=False):
        close = number(row.Close)
        if close is not None:
            series.append({"date": row.Date.strftime("%Y-%m-%d"), "close": close})
    return series


def market_series(root, manifest, day=None, limit=1000):
    file, checksum = _nifty_file(root, manifest)
    return _nifty_series(file, checksum, day, limit) if file is not None else []


def market_close(root, manifest, day):
    file, _ = _nifty_file(root, manifest)
    if file is not None:
        table = pd.read_parquet(file, columns=["Close"], filters=[("Date", "==", pd.Timestamp(day))])
        if len(table) == 1:
            return number(table["Close"].iloc[0])
    return None


def market_metrics(root, manifest, day, features):
    fields = FEATURES[3:]
    common = {}
    for field in fields:
        observations = {row[field] for row in features.values() if row[field] is not None}
        common[field] = next(iter(observations)) if len(observations) == 1 else None
    return {**common, "nifty_close": market_close(root, manifest, day)}


def normalize_prices(history):
    first = next((p["close"] for p in history if number(p["close"]) and p["close"] > 0), None)
    return [{"date": p["date"], "value": p["close"] / first * 100} for p in history
            if first and number(p["close"]) and p["close"] > 0]


def coverage_note(name):
    if name.startswith("beta_"):
        return "Shadow beta research. Requires a verified benchmark lookback and eligible saved score."
    return None
