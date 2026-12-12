"""StockReason v0.14.0 — Cached Data Hub & Quantitative Risk/Research Analytics."""

from __future__ import annotations

import json
from hashlib import sha256
from zoneinfo import ZoneInfo
import logging
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm as normal_dist

from src.evaluation.comparison import build_model_comparison_table
from src.risk.intervals import SplitConformalIntervalEngine
from src.risk.probability import evaluate_probability_calibration
from src.risk.volatility import (
    StandardizedVolatilityForecaster,
    compute_forward_realized_variance,
    compute_normalized_qlike_loss,
)
from src.inference.releases import active_release, ReleaseError
from src.utils.calendar import get_target_trading_date, observed_sessions, parse_observation_date
from src.utils.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_METRICS_DIR,
)

logger = logging.getLogger("stockreason_data_hub")

STOCK_METADATA: Dict[str, Dict[str, str]] = {
    "RELIANCE.NS": {"name": "Reliance Industries Ltd.", "sector": "Energy & Conglomerates", "universe": "NIFTY 50"},
    "TCS.NS": {"name": "Tata Consultancy Services", "sector": "IT Services", "universe": "NIFTY 50"},
    "INFY.NS": {"name": "Infosys Ltd.", "sector": "IT Services", "universe": "NIFTY 50"},
    "HDFCBANK.NS": {"name": "HDFC Bank Ltd.", "sector": "Banking & Finance", "universe": "NIFTY 50 / Bank"},
    "ICICIBANK.NS": {"name": "ICICI Bank Ltd.", "sector": "Banking & Finance", "universe": "NIFTY 50 / Bank"},
    "BHARTIARTL.NS": {"name": "Bharti Airtel Ltd.", "sector": "Telecommunications", "universe": "NIFTY 50"},
    "ITC.NS": {"name": "ITC Ltd.", "sector": "Consumer Goods (FMCG)", "universe": "NIFTY 50"},
    "LT.NS": {"name": "Larsen & Toubro Ltd.", "sector": "Infrastructure & Engineering", "universe": "NIFTY 50"},
    "SBIN.NS": {"name": "State Bank of India", "sector": "Banking & Finance", "universe": "NIFTY 50 / Bank"},
    "AXISBANK.NS": {"name": "Axis Bank Ltd.", "sector": "Banking & Finance", "universe": "NIFTY 50 / Bank"},
    "KOTAKBANK.NS": {"name": "Kotak Mahindra Bank", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
    "INDUSINDBK.NS": {"name": "IndusInd Bank Ltd.", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
    "BANKBARODA.NS": {"name": "Bank of Baroda", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
    "PNB.NS": {"name": "Punjab National Bank", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
    "AUBANK.NS": {"name": "AU Small Finance Bank", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
    "IDFCFIRSTB.NS": {"name": "IDFC First Bank Ltd.", "sector": "Banking & Finance", "universe": "NIFTY Bank"},
}

INDEX_METADATA = [
    {"symbol": "^NSEI", "name": "NIFTY 50", "category": "Broad Market", "file": "nifty_50.parquet"},
    {"symbol": "^NSEBANK", "name": "NIFTY Bank", "category": "Sectoral", "file": "nifty_bank.parquet"},
    {"symbol": "^INDIAVIX", "name": "India VIX", "category": "Volatility", "file": "india_vix.parquet"},
]


def _clean_float(val: Any, default: float = 0.0) -> float:
    """Converts numpy/pandas scalars to finite JSON-safe floats."""
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _normalize_ticker(symbol: str) -> str:
    s = symbol.strip().upper()
    if s in STOCK_METADATA:
        return s
    if not s.endswith(".NS") and f"{s}.NS" in STOCK_METADATA:
        return f"{s}.NS"
    return s


class StockReasonDataHub:
    """Loads, caches, and serves verified local market, sentiment, risk, and benchmark datasets."""

    def __init__(self):
        self._price_features: Optional[pd.DataFrame] = None
        self._raw_prices: Optional[pd.DataFrame] = None
        self._sentiment_features: Optional[pd.DataFrame] = None
        self._headlines: Optional[pd.DataFrame] = None
        self._predictions: Optional[Dict[str, Any]] = None
        self._model_comparison: Optional[Dict[str, Any]] = None
        self._manifest: Optional[Dict[str, Any]] = None
        self._model_config: Optional[Dict[str, Any]] = None
        self._feature_registry: Optional[Dict[str, Any]] = None
        self._file_cache = {}
        self._dataset_manifest = {}
        self._risk_cache: Dict[str, Dict[str, Any]] = {}

    def _load_json(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _versioned(self, name, path, reader):
        for _ in range(2):
            try:
                stat = path.stat()
            except FileNotFoundError:
                stat = None
            version = (stat.st_ino, stat.st_size, stat.st_mtime_ns) if stat else None
            if name in self._file_cache and self._file_cache[name][0] == version:
                return self._file_cache[name][1]
            if stat:
                value = reader(path)
                digest = sha256(path.read_bytes()).hexdigest()
                try:
                    final = path.stat()
                except FileNotFoundError:
                    continue
                if version != (final.st_ino, final.st_size, final.st_mtime_ns):
                    continue
            else:
                value = pd.DataFrame() if path.suffix == ".parquet" else {}
                digest = None
            date_field = next((col for col in ("date", "timestamp") if isinstance(value, pd.DataFrame) and col in value), None)
            source_date = None
            if date_field and len(value):
                latest = pd.to_datetime(value[date_field], errors="coerce").max()
                source_date = str(latest.date()) if pd.notna(latest) else None
            self._dataset_manifest[name] = {
                "source_date": source_date,
                "row_count": len(value),
                "sha256": digest,
                "last_refreshed": datetime.fromtimestamp(stat.st_mtime, ZoneInfo("Asia/Kolkata")).isoformat() if stat else None,
            }
            if name in {"price_features", "raw_prices"}:
                self._risk_cache.clear()
            self._file_cache[name] = version, value
            return value
        raise OSError(f"Dataset {name} changed while loading")

    @staticmethod
    def _read_prices(path):
        rows = pd.read_parquet(path)
        rows["date"] = pd.to_datetime(rows["date"])
        columns = ["ticker", "date"] if "ticker" in rows else ["date"]
        return rows.sort_values(columns).reset_index(drop=True)

    @property
    def price_features(self):
        if self._price_features is not None:
            return self._price_features
        return self._versioned("price_features", DATA_PROCESSED_DIR / "price_features.parquet", self._read_prices)

    @property
    def raw_prices(self):
        if self._raw_prices is not None:
            return self._raw_prices
        return self._versioned("raw_prices", DATA_RAW_DIR / "prices/all_stocks_raw.parquet", self._read_prices)

    @property
    def sentiment_features(self):
        return self._versioned("sentiment", DATA_PROCESSED_DIR / "sentiment_features.parquet", self._read_prices)

    @property
    def headlines(self):
        return self._versioned("headlines", DATA_RAW_DIR / "news/headlines.parquet", pd.read_parquet)

    @property
    def predictions(self):
        return self._versioned("predictions", DATA_PROCESSED_DIR / "predictions.json", self._load_json)

    @property
    def model_comparison(self):
        return self._versioned("model_comparison", RESULTS_METRICS_DIR / "model_comparison.json", self._load_json)

    @property
    def manifest(self):
        return self._versioned("model_manifest", MODELS_DIR / "manifest.json", self._load_json)

    @property
    def model_config(self):
        return self._versioned("model_config", MODELS_DIR / "config.json", self._load_json)

    @property
    def feature_registry(self):
        return self._versioned("feature_registry", PROJECT_ROOT / "feature_registry.json", self._load_json)

    def get_index_df(self, symbol):
        meta = next((item for item in INDEX_METADATA if item["symbol"] == symbol), None)
        if meta is None:
            return pd.DataFrame()
        return self._versioned(symbol, DATA_RAW_DIR / "indices" / meta["file"], self._read_prices)

    def dataset_manifest(self):
        _ = self.price_features, self.raw_prices, self.sentiment_features, self.headlines, self.predictions
        for index in INDEX_METADATA:
            self.get_index_df(index["symbol"])
        return dict(self._dataset_manifest)

    def get_available_tickers(self) -> List[str]:
        if not self.price_features.empty:
            return sorted(self.price_features["ticker"].unique().tolist())
        if not self.raw_prices.empty:
            return sorted(self.raw_prices["ticker"].unique().tolist())
        return []

    def get_latest_date_str(self) -> Optional[str]:
        if not self.price_features.empty:
            return self.price_features["date"].max().strftime("%Y-%m-%d")
        return None

    def get_stock_history_df(self, ticker: str) -> pd.DataFrame:
        norm = _normalize_ticker(ticker)
        pf = self.price_features
        if not pf.empty:
            sub = pf[pf["ticker"] == norm]
            if not sub.empty:
                return sub.copy()
        rp = self.raw_prices
        if not rp.empty:
            sub = rp[rp["ticker"] == norm]
            if not sub.empty:
                return sub.copy()
        return pd.DataFrame()

    def get_latest_features_for_model(
        self, ticker: str, feature_names: List[str], reference_date: Optional[str] = None,
        close: Optional[float] = None, *, bundle_dir=None,
    ) -> Optional[Dict[str, float]]:
        """Load the same named feature representation used to fit the research models."""
        try:
            _, directory, _ = active_release(bundle_dir or MODELS_DIR)
        except ReleaseError:
            return None
        path = directory / "features_latest.parquet"
        if not path.is_file() or any(
            name.startswith("Column_") or name.isdigit() for name in feature_names
        ):
            return None
        day = pd.Timestamp(reference_date).normalize() if reference_date else pd.Timestamp.now(
            tz="Asia/Kolkata"
        ).tz_localize(None).normalize()
        symbols = [_normalize_ticker(ticker).removesuffix(".NS")]
        try:
            rows = pd.read_parquet(path, filters=[("symbol", "in", symbols), ("date", "==", day)])
        except (ValueError, TypeError, OSError):
            return None
        if len(rows) != 1 or not set(feature_names).issubset(rows.columns):
            return None
        row = rows.iloc[0]
        if close is not None and not np.isclose(close, row.close, atol=.01, rtol=0):
            return None
        return {name: _clean_float(row[name], default=np.nan) for name in feature_names}

    def model_identity(self):
        try:
            release, directory, manifest = active_release(MODELS_DIR)
            integrity = "verified"
            run = self._load_json(directory / "manifest.json")
        except ReleaseError:
            release, manifest, integrity, run = None, {}, "unavailable", {}
        return {
            "release_version": release, "artifact_integrity": integrity,
            "serving_artifacts": {
                name: {
                    "experiment_id": "sha256:" + item["sha256"],
                    "target": manifest.get("probability_target" if name.startswith("excess") else "price_target"),
                    "cohort": run.get("diagnostic_period"),
                    "snapshot_date": manifest.get("snapshot_date"),
                    "approval_state": "research_only",
                }
                for name, item in manifest.get("artifacts", {}).items()
                if "trees" in item
            },
            "archival_rank_reference": {
                "label": "archival, different artifact",
                "model_id": "F8_LightGBM_direct_log", "daily_rank_ic": 0.0732,
                "cohort": "archived 2024–2026 diagnostic prediction tape",
            },
            "research_ranker_published": False,
        }

    def get_system_status(self) -> Dict[str, Any]:
        tickers = self.get_available_tickers()
        latest_str = self.get_latest_date_str()
        comp = self.model_comparison
        nc = comp.get("no_change_reference", {})
        lgb_entry = next(
            (m for m in comp.get("model_results", []) if m.get("model_name") == "F8_LightGBM_direct_log"),
            {},
        )
        best_rank_ic = _clean_float(
            lgb_entry.get("diag_metrics", {}).get("mean_rank_ic"),
            0.0732,
        )
        latest_dt = pd.Timestamp(latest_str).date() if latest_str else None
        is_stale = latest_dt is None or (datetime.now(ZoneInfo("Asia/Kolkata")).date() - latest_dt).days > 5

        identity = self.model_identity()
        return {
            "status": "DEGRADED" if is_stale or identity["artifact_integrity"] != "verified" else "ACTIVE",
            "version": "0.14.0",
            "primary_horizon_days": 21,
            "default_baseline": "No-Change Random Walk",
            "baseline_mae_inr": round(_clean_float(nc.get("inr_price_mae"), 103.40), 2),
            "baseline_mape_pct": _clean_float(nc.get("true_price_mape"), 8.7648),
            "ml_promotion_status": "EXPERIMENTAL_NOT_PROMOTED",
            "data_as_of": latest_str,
            "model_version": "0.14.0",
            "rolling_oos_rank_ic": None,
            **identity,
            "edge_verdict": "Archival ranking reference. No-Change is the nominal baseline.",
            "is_stale": is_stale,
            "freshness_message": (
                f"Historical cohort through {latest_str}" if is_stale else f"Current through {latest_str}"
            ),
            "last_refreshed": self.dataset_manifest()["price_features"]["last_refreshed"],
            "datasets": self.dataset_manifest(),
            "tickers_loaded": len(tickers),
            "predictions_loaded": len(self.predictions),
            "sentiment_loaded": int(self.sentiment_features["ticker"].nunique())
            if not self.sentiment_features.empty
            else 0,
            "signals_generated": len(tickers),
            "data_source": "NSE Historical Parquet + FinBERT + v0.14.0 Benchmarks",
        }

    def get_universes(self) -> Dict[str, Any]:
        stocks_out = []
        for ticker in self.get_available_tickers():
            df = self.get_stock_history_df(ticker)
            if df.empty:
                continue
            latest = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else latest
            curr_price = _clean_float(latest.get("close"))
            prev_close = _clean_float(prev.get("close"), curr_price)
            day_chg = ((curr_price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            meta = STOCK_METADATA.get(ticker, {"name": ticker, "sector": "Equities", "universe": "NSE"})
            stocks_out.append({
                "ticker": ticker,
                "name": meta["name"],
                "sector": meta["sector"],
                "universe": meta["universe"],
                "current_price": round(curr_price, 2),
                "day_change_pct": round(day_chg, 2),
            })

        indices_out = []
        for idx_meta in INDEX_METADATA:
            idx_df = self.get_index_df(idx_meta["symbol"])
            base_level = _clean_float(idx_df.iloc[-1]["close"]) if not idx_df.empty else None
            indices_out.append({
                "symbol": idx_meta["symbol"],
                "name": idx_meta["name"],
                "category": idx_meta["category"],
                "base_level": round(base_level, 2) if base_level is not None else None,
            })

        return {"indices": indices_out, "stocks": stocks_out}

    def get_market_overview(self) -> Dict[str, Any]:
        indices_out = []
        vix_level = None
        vix_change = None
        for idx_meta in INDEX_METADATA:
            idx_df = self.get_index_df(idx_meta["symbol"])
            if idx_df.empty:
                continue
            latest = idx_df.iloc[-1]
            prev = idx_df.iloc[-2] if len(idx_df) > 1 else latest
            lvl = _clean_float(latest["close"])
            prev_lvl = _clean_float(prev["close"], lvl)
            chg = ((lvl - prev_lvl) / prev_lvl * 100.0) if prev_lvl > 0 else 0.0
            if idx_meta["symbol"] == "^INDIAVIX":
                vix_level, vix_change = lvl, chg
            indices_out.append({
                "symbol": idx_meta["symbol"],
                "name": idx_meta["name"],
                "level": round(lvl, 2),
                "change_pct": round(chg, 2),
                "status": "HIGH" if (idx_meta["symbol"] == "^INDIAVIX" and lvl >= 20) else "ACTIVE",
            })

        # Compute breadth from latest session in price_features
        pf = self.price_features
        advancing_pct = None
        avg_rsi = None
        if not pf.empty:
            latest_dt = pf["date"].max()
            latest_slice = pf[pf["date"] == latest_dt]
            if "return_1d" in latest_slice.columns and len(latest_slice) > 0:
                advancing_pct = _clean_float(latest_slice["return_1d"].dropna().gt(0).mean() * 100.0, None)
            if "rsi_14" in latest_slice.columns and len(latest_slice) > 0:
                avg_rsi = _clean_float(latest_slice["rsi_14"].mean(), None)

        if vix_level is None:
            regime = None
        elif vix_level >= 20.0:
            regime = "High Volatility (VIX >= 20)"
        elif vix_level >= 15.0:
            regime = "Moderate Volatility (VIX 15-20)"
        else:
            regime = "Low Volatility (VIX < 15)"

        return {
            "indices": indices_out,
            "macro": [
                {"name": "India VIX", "value": vix_level, "change_pct": vix_change},
                {"name": "Pilot Breadth (% Adv)", "value": advancing_pct, "change_pct": None},
                {"name": "Mean RSI (14)", "value": avg_rsi, "change_pct": None},
            ],
            "market_regime": regime,
            "unavailable_reason": "market_observations_missing" if regime is None else None,
            "active_coverage_count": len(self.get_available_tickers()),
        }

    def get_stock_prices(self, ticker: str, days: int = 180) -> Dict[str, Any]:
        def observed(value, precision=2):
            number = _clean_float(value, None)
            return round(number, precision) if number is not None else None

        norm = _normalize_ticker(ticker)
        df = self.get_stock_history_df(norm)
        if df.empty:
            raise KeyError(f"Ticker {ticker} not found")

        meta = STOCK_METADATA.get(norm, {"name": norm, "sector": "Equities", "universe": "NSE"})
        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest
        curr_price = _clean_float(latest.get("close"))
        prev_close = _clean_float(prev.get("close"), curr_price)
        day_chg = ((curr_price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

        tail_df = df.tail(max(10, min(days, len(df))))
        history = []
        for _, row in tail_df.iterrows():
            close = _clean_float(row.get("close"))
            sma20 = observed(row.get("sma_20"))
            sma50 = observed(row.get("sma_50"))
            vix = _clean_float(row.get("vix_close"), None)
            raw_regime = row.get("market_regime")
            if isinstance(raw_regime, str) and raw_regime.strip():
                regime = raw_regime.strip()
            elif vix is not None and vix >= 20:
                regime = "high_volatility"
            elif sma20 is not None and sma50 is not None and close >= sma50 and sma20 >= sma50:
                regime = "bullish_trend"
            elif sma20 is not None and sma50 is not None and close < sma50 and sma20 < sma50:
                regime = "bearish_trend"
            else:
                regime = None

            history.append({
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "open": observed(row.get("open"), 2),
                "high": observed(row.get("high"), 2),
                "low": observed(row.get("low"), 2),
                "close": round(close, 2),
                "volume": observed(row.get("volume"), 0),
                "sma_20": sma20,
                "sma_50": sma50,
                "rsi_14": observed(row.get("rsi_14"), 2),
                "macd_line_12_26": observed(row.get("macd_line_12_26"), 3),
                "macd_signal": observed(row.get("macd_signal_12_26"), 3),
                "bb_upper": observed(row.get("bb_upper_20"), 2),
                "bb_lower": observed(row.get("bb_lower_20"), 2),
                "regime": regime,
            })

        return {
            "ticker": norm,
            "name": meta["name"],
            "sector": meta["sector"],
            "universe": meta["universe"],
            "current_price": round(curr_price, 2),
            "day_change_pct": round(day_chg, 2),
            "quote_status": "LAST_CLOSE",
            "quote_updated_at": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
            "history": history,
        }

    def get_stock_sentiment(self, ticker: str) -> Dict[str, Any]:
        norm = _normalize_ticker(ticker)
        if self.get_stock_history_df(norm).empty:
            raise KeyError(f"Ticker {ticker} not found")
        hl_df = self.headlines
        stock_hl = hl_df[hl_df["ticker"] == norm].copy() if not hl_df.empty else pd.DataFrame()

        if stock_hl.empty:
            news_json = DATA_RAW_DIR / "news" / f"{norm}_news.json"
            if news_json.exists():
                raw = self._load_json(news_json)
                if isinstance(raw, list):
                    stock_hl = pd.DataFrame(raw)

        headlines_out = []
        if not stock_hl.empty:
            if "timestamp" in stock_hl.columns:
                stock_hl = stock_hl.sort_values("timestamp", ascending=False)
            for idx, row in stock_hl.head(25).iterrows():
                score = _clean_float(row.get("score_finbert", row.get("sentiment_score", 0.0)))
                label = str(row.get("sentiment_label", "neutral")).lower()
                if label not in ("positive", "neutral", "negative"):
                    label = "positive" if score > 0.1 else ("negative" if score < -0.1 else "neutral")
                headlines_out.append({
                    "id": f"{norm}-{idx}",
                    "headline": str(row.get("title", row.get("headline", ""))),
                    "source": str(row.get("source", "Financial Feed")),
                    "published_at": str(row.get("timestamp", row.get("date", ""))),
                    "sentiment_score": round(score, 4),
                    "sentiment_label": label,
                    "confidence": round(_clean_float(row.get("confidence"), 0.5), 4),
                    "url": str(row.get("url", "")) if row.get("url") else None,
                })

        sf = self.sentiment_features
        sf_stock = sf[sf["ticker"] == norm] if not sf.empty else pd.DataFrame()
        if not sf_stock.empty:
            latest_sf = sf_stock.iloc[-1]
            avg_score = _clean_float(latest_sf.get("sentiment_mean"), None)
            bull_ratio = _clean_float(latest_sf.get("sentiment_pos_ratio"), None)
            bear_ratio = _clean_float(latest_sf.get("sentiment_neg_ratio"), None)
            mom_3d = _clean_float(latest_sf.get("sentiment_momentum_3d"), None)
            mom_7d = _clean_float(latest_sf.get("sentiment_momentum_7d"), None)
            has_div = bool(_clean_float(latest_sf.get("sentiment_divergence_flag"), 0) > 0)
            desc = latest_sf.get("divergence_desc")
            div_msg = desc if isinstance(desc, str) and desc else None
        else:
            scores = [h["sentiment_score"] for h in headlines_out]
            avg_score = float(np.mean(scores)) if scores else None
            bull_ratio = float(np.mean([1.0 if h["sentiment_label"] == "positive" else 0.0 for h in headlines_out])) if headlines_out else None
            bear_ratio = float(np.mean([1.0 if h["sentiment_label"] == "negative" else 0.0 for h in headlines_out])) if headlines_out else None
            mom_3d = None
            mom_7d = None
            has_div = None
            div_msg = None

        if avg_score is None:
            tone = None
        elif avg_score >= 0.15:
            tone = "bullish"
        elif avg_score <= -0.15:
            tone = "bearish"
        else:
            tone = "neutral"

        return {
            "ticker": norm,
            "avg_sentiment_score": round(avg_score, 4) if avg_score is not None else None,
            "unavailable_reason": "sentiment_observations_missing" if avg_score is None else None,
            "sentiment_label": tone,
            "article_count": len(headlines_out),
            "bullish_ratio": round(bull_ratio, 4) if bull_ratio is not None else None,
            "bearish_ratio": round(bear_ratio, 4) if bear_ratio is not None else None,
            "sentiment_momentum_3d": round(mom_3d, 4) if mom_3d is not None else None,
            "sentiment_momentum_7d": round(mom_7d, 4) if mom_7d is not None else None,
            "divergence_alert": {
                "has_divergence": has_div,
                "message": div_msg,
            },
            "headlines": headlines_out,
        }

    def get_stock_risk_profile(self, ticker: str, as_of=None) -> Dict[str, Any]:
        """Runs v0.14.0 econometric volatility + split-conformal intervals + BSS calibration gate."""
        norm = _normalize_ticker(ticker)
        df = self.get_stock_history_df(norm)
        if df.empty:
            raise KeyError(f"Ticker {ticker} not found")
        cutoff = pd.Timestamp(parse_observation_date(as_of)) if as_of is not None else df["date"].max()
        df = df.loc[df.date.le(cutoff)]
        cache_key = (norm, cutoff)
        if cache_key in self._risk_cache:
            return self._risk_cache[cache_key]
        if len(df) < 120:
            return {"status": "unavailable", "unavailable_reason": "insufficient_as_of_history",
                    "conformal_intervals": [], "as_of_date": str(cutoff.date())}

        work = df[["date", "close"]].copy()
        work["symbol"] = norm
        work["date"] = pd.to_datetime(work["date"])
        work = work.sort_values("date").reset_index(drop=True)
        work["ret_1d"] = work["close"].pct_change().fillna(0.0)
        sessions = observed_sessions()
        realization = pd.Series(sessions[21:], index=sessions[:-21])
        work["realized"] = work.date.map(realization)
        future_price = work["realized"].map(work.drop_duplicates("date").set_index("date").close)
        work["target_ret_21d"] = future_price / work.close - 1.0

        # Chronological split: 60% train, 20% calib, 20% eval
        n = len(work)
        i_cal = int(n * 0.60)
        i_eval = int(n * 0.80)
        train_df = work.iloc[:i_cal].copy()

        vol_engine = StandardizedVolatilityForecaster(horizon=21)
        vol_engine.fit_models(train_df, return_col="ret_1d")
        vol_preds = vol_engine.predict(work, return_col="ret_1d")
        fwd_var = compute_forward_realized_variance(work, horizon=21, return_col="ret_1d")
        fwd_var = fwd_var.where(work.date.shift(-21).eq(work.realized))

        # Evaluate QLIKE on eval slice
        eval_mask = np.zeros(n, dtype=bool)
        eval_mask[i_eval:] = True
        eval_mask &= np.isfinite(fwd_var.values) & (fwd_var.values > 0)

        qlike_summary: Dict[str, Optional[float]] = {}
        for key, var_key in [
            ("trailing_60d", "var_trailing60d"),
            ("ewma_94", "var_ewma"),
            ("garch_11", "var_garch"),
            ("har_rv", "var_har_rv"),
        ]:
            if np.sum(eval_mask) > 10:
                q_arr = compute_normalized_qlike_loss(
                    fwd_var.values[eval_mask],
                    vol_preds[var_key].values[eval_mask],
                )
                qlike_summary[key] = round(_clean_float(np.mean(q_arr)), 4)
            else:
                qlike_summary[key] = None

        latest_close = _clean_float(work["close"].iloc[-1])
        latest_vols = {
            "trailing_60d_pct": round(_clean_float(vol_preds["vol_trailing60d"].iloc[-1]) * 100.0, 2),
            "ewma_94_pct": round(_clean_float(vol_preds["vol_ewma"].iloc[-1]) * 100.0, 2),
            "garch_11_pct": round(_clean_float(vol_preds["vol_garch"].iloc[-1]) * 100.0, 2),
            "har_rv_pct": round(_clean_float(vol_preds["vol_har_rv"].iloc[-1]) * 100.0, 2),
        }

        # Volatility series (last 120 sessions)
        tail_idx = max(0, n - 120)
        vol_series = []
        for idx in range(tail_idx, n):
            vol_series.append({
                "date": work["date"].iloc[idx].strftime("%Y-%m-%d"),
                "ewma_vol_pct": round(_clean_float(vol_preds["vol_ewma"].iloc[idx]) * 100.0, 2),
                "trailing_60d_vol_pct": round(_clean_float(vol_preds["vol_trailing60d"].iloc[idx]) * 100.0, 2),
                "garch_vol_pct": round(_clean_float(vol_preds["vol_garch"].iloc[idx]) * 100.0, 2),
                "har_rv_vol_pct": round(_clean_float(vol_preds["vol_har_rv"].iloc[idx]) * 100.0, 2),
            })

        # Split-conformal intervals scaled by 21D EWMA horizon volatility
        sigma_21d = np.sqrt(vol_preds["var_ewma"].values * (21.0 / 252.0))
        calibration = work.date.ge(work.date.iloc[i_cal]) & work.realized.lt(work.date.iloc[i_eval])
        cal_df = work.loc[calibration]
        ev_df = work.iloc[i_eval:]

        conformal = SplitConformalIntervalEngine(nominal_coverages=[0.50, 0.80, 0.90, 0.95])
        y_cal = cal_df["target_ret_21d"].values
        f_cal = np.zeros_like(y_cal)
        sig_cal = sigma_21d[calibration.to_numpy()]
        conformal.fit_calibration(y_cal, f_cal, sigma_calib=sig_cal, downside_threshold=-0.05)

        y_ev = ev_df["target_ret_21d"].values
        f_ev = np.zeros_like(y_ev)
        sig_ev = sigma_21d[i_eval:]
        eval_intervals = conformal.evaluate_intervals(y_ev, f_ev, sigma_eval=sig_ev)

        curr_sig_21d = float(sigma_21d[-1])
        current_bands = conformal.predict_intervals(np.array([0.0]), np.array([curr_sig_21d]))

        intervals_list = []
        for cov in conformal.calibrated_quantiles:
            key = f"{int(cov * 100)}pct"
            ev_stats = eval_intervals.get(key, {})
            low_ret, high_ret = current_bands[cov]
            l_ret = _clean_float(low_ret[0])
            h_ret = _clean_float(high_ret[0])
            intervals_list.append({
                "coverage_label": f"{int(cov * 100)}%",
                "nominal_coverage": cov,
                "empirical_coverage": _clean_float(ev_stats.get("empirical_coverage"), None),
                "coverage_error": _clean_float(ev_stats.get("coverage_error"), None),
                "return_lower": round(l_ret, 4),
                "return_upper": round(h_ret, 4),
                "price_lower": round(latest_close * (1.0 + l_ret), 2),
                "price_upper": round(latest_close * (1.0 + h_ret), 2),
                "winkler_score": _clean_float(ev_stats.get("winkler_score"), None),
                "miss_lower_tail": _clean_float(ev_stats.get("miss_lower_tail"), None),
                "miss_upper_tail": _clean_float(ev_stats.get("miss_upper_tail"), None),
                "calibrated_multiplier": _clean_float(ev_stats.get("calibrated_multiplier"), None),
            })

        # Downside probability gate using Brier Skill Score
        valid_ev = np.isfinite(y_ev) & np.isfinite(sig_ev) & (sig_ev > 0)
        if np.sum(valid_ev) > 10:
            y_bin = (y_ev[valid_ev] < -0.05).astype(int)
            p_down = normal_dist.cdf((-0.05 - 0.0) / np.maximum(sig_ev[valid_ev], 1e-4))
            prob_gate = evaluate_probability_calibration(
                y_bin, p_down, base_rate=conformal.historical_downside_base_rate
            )
        else:
            prob_gate = {
                "brier_score_model": None,
                "brier_score_reference": None,
                "brier_skill_score": -1.0,
                "base_rate": conformal.historical_downside_base_rate,
                "is_calibrated": False,
                "action": "SUPPRESS_PROBABILITY",
            }

        garch_omega, garch_alpha, garch_beta = vol_engine.garch_params or (1e-5, 0.05, 0.90)
        har_coefs = (
            [round(float(c), 4) for c in vol_engine.har_model.coef_.tolist()]
            if vol_engine.har_model is not None
            else [0.2, 0.3, 0.5]
        )

        profile = {
            "ticker": norm,
            "as_of_date": work["date"].iloc[-1].strftime("%Y-%m-%d"),
            "current_price": round(latest_close, 2),
            "horizon_days": 21,
            "target_trading_date": get_target_trading_date(work["date"].iloc[-1], horizon_days=21),
            "calibration_last_realization": str(cal_df.realized.max().date()) if not cal_df.empty else None,
            "evaluation_start": str(work.date.iloc[i_eval].date()),
            "unavailable_reason": None if intervals_list else "insufficient_calibration_observations",
            "volatility_latest": latest_vols,
            "qlike_loss": qlike_summary,
            "garch_params": {
                "omega": float(garch_omega),
                "alpha": round(float(garch_alpha), 4),
                "beta": round(float(garch_beta), 4),
                "persistence": round(float(garch_alpha + garch_beta), 4),
                "converged": bool(vol_engine.garch_fitted),
            },
            "har_rv_coefs": {
                "daily": har_coefs[0] if len(har_coefs) > 0 else 0.2,
                "weekly": har_coefs[1] if len(har_coefs) > 1 else 0.3,
                "monthly": har_coefs[2] if len(har_coefs) > 2 else 0.5,
            },
            "volatility_series": vol_series,
            "conformal_intervals": intervals_list,
            "probability_calibration": prob_gate,
        }
        self._risk_cache[cache_key] = profile
        return profile

    def get_stock_predictions(self, ticker: str) -> Dict[str, Any]:
        norm = _normalize_ticker(ticker)
        df = self.get_stock_history_df(norm)
        if df.empty:
            raise KeyError(f"Ticker {ticker} not found")
        latest_row = df.iloc[-1]
        latest_close = _clean_float(latest_row["close"])
        latest_date = pd.Timestamp(latest_row["date"]).strftime("%Y-%m-%d")

        pred_entry = self.predictions.get(norm, {})
        risk = self.get_stock_risk_profile(norm)
        int80 = next((i for i in risk["conformal_intervals"] if i["coverage_label"] == "80%"), None)
        prob_cal = risk["probability_calibration"]

        forecast_origin = pred_entry.get("prediction_date") or pred_entry.get("date")
        # Preserve archived values and disclose quote and forecast origins independently.
        raw_horizons = pred_entry.get("horizons", {})
        horizons_out: Dict[str, Any] = {}
        for h_key in ("1D", "1W", "1M", "6M"):
            h_raw = raw_horizons.get(h_key, {})
            exp_ret = _clean_float(h_raw.get("expected_return"), None)
            unc_std = _clean_float(h_raw.get("uncertainty_std"), None)
            horizons_out[h_key] = {
                "expected_return": exp_ret,
                "predicted_price": _clean_float(h_raw.get("predicted_price"), None),
                "confidence": None,
                "uncertainty_std": unc_std,
                "lower_bound": _clean_float(h_raw.get("lower_bound"), None),
                "upper_bound": _clean_float(h_raw.get("upper_bound"), None),
                "unavailable_reason": "unverified_archived_prediction" if not h_raw else None,
            }

        return {
            "ticker": norm,
            **self.release_policy(),
            "prediction_date": forecast_origin,
            "price_origin_date": latest_date,
            "current_price": round(latest_close, 2),
            "horizons": horizons_out,
            "shap_explainability": pred_entry.get("shap_explainability", []),
            "interval_80": [int80["return_lower"], int80["return_upper"]] if int80 else None,
            "interval_coverage_observed": int80["empirical_coverage"] if int80 else None,
            "forecast_origin_date": forecast_origin,
            "target_trading_date": get_target_trading_date(forecast_origin, horizon_days=21) if forecast_origin else None,
            "calibration_action": prob_cal.get("action", "SUPPRESS_PROBABILITY"),
        }

    def release_policy(self) -> Dict[str, str]:
        try:
            _, directory, _ = active_release(MODELS_DIR)
            approval = self._load_json(directory / "excess_calibration_21d.json")
        except ReleaseError:
            return {"status": "research_only", "reason": "serving_bundle_unavailable"}
        reason = "no_serving_rank_release" if approval.get("approved") else "calibration_not_approved"
        return {"status": "research_only", "reason": reason}

    def get_stock_signal(self, ticker: str) -> Dict[str, Any]:
        norm = _normalize_ticker(ticker)
        history = self.get_stock_history_df(norm)
        if history.empty:
            raise KeyError(f"Ticker {ticker} not found")
        latest = history.iloc[-1]
        meta = STOCK_METADATA.get(norm, {"name": norm, "sector": "Equities", "universe": "NSE"})
        sentiment = self.get_stock_sentiment(norm)
        return {
            **self.release_policy(), "ticker": norm, **meta,
            "current_price": _clean_float(latest["close"], None),
            "price_origin_date": str(pd.Timestamp(latest["date"]).date()),
            "watchlist_context": {
                "rsi": _clean_float(latest.get("rsi_14"), None),
                "sma_50": _clean_float(latest.get("sma_50"), None),
                "india_vix": _clean_float(latest.get("vix_close"), None),
                "sentiment": sentiment["avg_sentiment_score"] if sentiment["article_count"] else None,
            },
        }

    def get_ranked_signals(self, include_all: bool = False) -> List[Dict[str, Any]]:
        tickers = self.get_available_tickers()
        return [self.get_stock_signal(ticker) for ticker in (tickers if include_all else tickers[:10])]

    def get_backtest(self) -> Dict[str, Any]:
        # Saved research summaries lack an executable order ledger.
        return {
            "status": "unavailable",
            "unavailable_reason": "verified_execution_ledger_unavailable",
            "strategy_metrics": None,
            "benchmark_metrics": None,
            "random_baseline_metrics": None,
            "confidence_calibration": [],
            "equity_curve": [],
        }

    def get_daily_digest(self) -> Dict[str, Any]:
        return {
            **self.release_policy(),
            "digest_date": self.get_latest_date_str(),
            "market_summary": "Historical watchlist context. Recommendations are unavailable.",
            "signal_upgrades": [], "signal_downgrades": [],
            "top_opportunities": [], "high_risk_alerts": [],
        }

    def get_model_report(self) -> Dict[str, Any]:
        archive = self._versioned(
            "legacy_replay", PROJECT_ROOT / "results/ranking_upgrade/legacy_replay.json", self._load_json
        )
        model = archive.get("F8_direct_log", {}).get("2024–2026", {})
        return {
            **self.model_identity(),
            "model_name": "Archived F8 direct log return",
            "verdict": "Archival comparison for a different artifact. No ranking model is approved.",
            "has_edge": False,
            "metrics": {
                "rank_ic": model.get("ic"), "rank_icir": model.get("daily_ir"),
                "mae": model.get("mae"), "dir_acc": model.get("accuracy"),
                "dir_acc_vs_base": model.get("acc_vs_base"), "n": model.get("n"),
                "brier": None, "rank_ic_ci_95": None,
            },
            "calibration": None, "backtest": None,
            "unavailable_reason": "no_verified_serving_calibration_or_execution_ledger",
        }

    def get_research_benchmarks(self) -> Dict[str, Any]:
        comp = self.model_comparison
        exp_results: Dict[str, Any] = {}
        for idx, row in enumerate(comp.get("model_results", [])):
            name = row.get("model_name", f"model_{idx}")
            key = "no_change" if "No-Change" in name else f"m_{idx}"
            diag = row.get("diag_metrics", {})
            exp_results[key] = {
                "name": name,
                "diag": {
                    "n_obs": diag.get("n_obs", 0),
                    "true_price_mape": diag.get("true_price_mape", 0.0),
                    "inr_price_mae": diag.get("inr_price_mae", 0.0),
                    "directional_accuracy": diag.get("directional_accuracy_pct", 0.0),
                    "mean_rank_ic": diag.get("mean_rank_ic", 0.0),
                    "rank_ic_ir": diag.get("rank_ic_ir", 0.0),
                },
            }

        hurdle_df = build_model_comparison_table(exp_results)
        hurdle_map = {r["name"]: r["hurdle_assessment"] for r in hurdle_df.to_dict(orient="records")}

        archive = self._versioned(
            "legacy_replay", PROJECT_ROOT / "results/ranking_upgrade/legacy_replay.json", self._load_json
        )
        legacy_tags = {
            "Historical Mean Return": "hist_mean", "Historical Median Return": "hist_median",
            "No-Change Baseline (Random Walk)": "no_change", "F8_LightGBM_direct_log": "F8_direct_log",
        }
        enriched_models = []
        for row in comp.get("model_results", []):
            item = dict(row)
            replay = archive.get(legacy_tags.get(row.get("model_name"), ""), {}).get("2024–2026", {})
            if replay:
                item["diag_metrics"] = {
                    **item.get("diag_metrics", {}),
                    "inr_price_mae": replay.get("mae"),
                    "directional_accuracy_pct": 100 * replay["accuracy"] if replay.get("accuracy") is not None else None,
                }
            item["hurdle_assessment"] = hurdle_map.get(row.get("model_name", ""), "SUB_HURDLE (<2%)")
            enriched_models.append(item)

        return {
            "release": comp.get("release", "v0.13C"),
            "horizon": comp.get("horizon", "21D"),
            "evaluation_cohort_obs": comp.get("evaluation_cohort_obs", 836297),
            "no_change_reference": comp.get("no_change_reference", {}),
            "strongest_statistical_baseline": comp.get("strongest_statistical_baseline", {}),
            "f8_development_selection": comp.get("f8_development_selection", {}),
            "best_development_model": comp.get("best_development_model", ""),
            "model_results": enriched_models,
            "regime_results": {},
            "regime_unavailable_reason": "legacy_regime_table_has_misattributed_models",
        }

    def get_research_features(self) -> Dict[str, Any]:
        reg = self.feature_registry
        families_raw = reg.get("families", {})
        families_out = []
        prev_features: set[str] = set()
        for fam_key in ["F0", "F1", "F2", "F3", "F4", "F5", "F6"]:
            f_data = families_raw.get(fam_key)
            if not f_data:
                continue
            feats = f_data.get("features", [])
            # Registry stores cumulative lists (F0..F3 and F2+F4/F5/F6); extract incremental features per family
            new_feats = [f for f in feats if f not in prev_features]
            prev_features.update(feats)
            status = f_data.get("status", "AVAILABLE_STAGE_B")
            populated = 0 if fam_key in ("F4", "F5") else len(new_feats)
            families_out.append({
                "family": fam_key,
                "description": f_data.get("description", ""),
                "status": "QUARANTINED_PRE_2024" if fam_key in ("F4", "F5") else status,
                "total_count": len(new_feats),
                "populated_count": populated,
                "features": new_feats,
            })

        return {
            "registry_version": reg.get("registry_version", "0.13.1"),
            "release": reg.get("release", "StockReason v0.13B"),
            "total_unique_features": reg.get("total_unique_features", 80),
            "populated_features_count": sum(f["populated_count"] for f in families_out),
            "quarantined_features_count": sum(f["total_count"] - f["populated_count"] for f in families_out),
            "families": families_out,
        }

    def get_research_manifest(self) -> Dict[str, Any]:
        figures = []
        if RESULTS_FIGURES_DIR.exists():
            for p in sorted(RESULTS_FIGURES_DIR.glob("*.png")):
                figures.append({
                    "filename": p.name,
                    "title": p.stem.replace("_", " ").title(),
                    "url": f"/api/research/figures/{p.name}",
                })
        return {
            "manifest": self.manifest,
            "config": self.model_config,
            "figures": figures,
        }
