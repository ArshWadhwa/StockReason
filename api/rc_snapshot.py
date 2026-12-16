"""Verified, read-only six-engine release-candidate predictions."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from scripts.refresh.hold import active_hold

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT / "data/refresh/rc_snapshots"
RELEASE = ROOT / "models/releases/v0.14.1-rc1/release_manifest.json"
FEATURES = ROOT / "data/derived/prospective_features_corrected_v1.parquet"
DIST = ROOT / "config/distribution_manifest.json"

FIELDS = {
    "overall_volatility_v1": "overall_volatility",
    "overnight_volatility_v1": "overnight_volatility",
    "liquidity_risk_v1": "liquidity_risk",
    "settlement_delivery_v1": "settlement_delivery",
    "downside_floor_v1": "downside_floor",
    "return_ranking_v1": "return_ranking_score",
}


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def source(metadata, artifact="predictions.parquet"):
    return (SNAPSHOTS / metadata["market_date"] / artifact).relative_to(ROOT).as_posix()


def load():
    hold = active_hold(ROOT)
    folders = [SNAPSHOTS / hold.as_of] if hold else sorted(SNAPSHOTS.glob("????-??-??"), reverse=True)
    for folder in folders:
        metadata = folder / "run_metadata.json"
        predictions = folder / "predictions.parquet"
        if metadata.is_file() and predictions.is_file():
            return _load(folder, metadata.stat().st_mtime_ns, predictions.stat().st_mtime_ns)
    raise FileNotFoundError("No completed release-candidate snapshot")


@lru_cache(maxsize=2)
def _load(folder, metadata_version, predictions_version):
    metadata = json.loads((folder / "run_metadata.json").read_text())
    if metadata["market_date"] != folder.name:
        raise ValueError("Release-candidate date disagrees with its folder")
    manifest = json.loads(RELEASE.read_text())
    predictions = folder / "predictions.parquet"
    if metadata["model_release_version"] != manifest["release_version"]:
        raise ValueError("Release-candidate snapshot has a different model release")
    if metadata["predictions_sha256"] != _sha(predictions):
        raise ValueError("Release-candidate predictions failed SHA-256 verification")
    if metadata["model_artifact_hashes"] != {k: v["sha256"] for k, v in manifest["engines"].items()}:
        raise ValueError("Release-candidate model hashes disagree with the release manifest")
    if any(_sha(RELEASE.parent / v["artifact"]) != v["sha256"] for v in manifest["engines"].values()):
        raise ValueError("Release-candidate model artifact failed SHA-256 verification")
    frame = pd.read_parquet(predictions)
    if len(frame) != metadata["total_securities"] or frame.symbol.duplicated().any():
        raise ValueError("Release-candidate snapshot has duplicate or missing securities")
    if set(frame.date.astype(str)) != {metadata["market_date"]}:
        raise ValueError("Release-candidate dates disagree")
    for engine, column in FIELDS.items():
        if int(frame[column].notna().sum()) != metadata["engine_eligibility"][engine]:
            raise ValueError(f"Release-candidate eligibility disagrees for {engine}")
    return metadata, manifest, frame.set_index("symbol", drop=False)


def value(row, column):
    x = row[column]
    return None if pd.isna(x) else float(x)


def feature_context(day=None):
    return _feature_context(day or load()[0]["market_date"])


@lru_cache(maxsize=2)
def _feature_context(day):
    dist = json.loads(DIST.read_text())
    entry = next(x for x in dist['required_runtime_data'] if x['path'] == 'data/derived/prospective_features_corrected_v1.parquet')
    if _sha(FEATURES) != entry['sha256']:
        raise ValueError('Release-candidate feature context failed SHA-256 verification')
    frame = pd.read_parquet(FEATURES)
    frame = frame.loc[pd.to_datetime(frame.date).dt.strftime('%Y-%m-%d') == day]
    if frame.symbol.duplicated().any():
        raise ValueError('Duplicate release-candidate feature context')
    fields = ('close', 'ret_21d', 'ret_63d', 'vol_20d', 'vol_60d',
              'delivery_pct', 'promoter_pct', 'fii_pct')
    return {row.symbol: {**{key: value(row, key) if key in frame else None for key in fields},
                         'close_date': day}
            for _, row in frame.iterrows()}


def price_history(symbol, day=None):
    return _price_history(symbol, day or load()[0]["market_date"])


@lru_cache(maxsize=256)
def _price_history(symbol, day):
    # The distributed feature table carries thirteen genuine recent closes.
    feature_context(day)  # Verify its distribution hash first.
    frame = pd.read_parquet(FEATURES, columns=['date', 'symbol', 'close'])
    rows = frame.loc[(frame.symbol == symbol) & (pd.to_datetime(frame.date) <= pd.Timestamp(day))].sort_values('date')
    return [{'date': pd.Timestamp(row.date).strftime('%Y-%m-%d'), 'close': float(row.close)}
            for row in rows.itertuples(index=False) if pd.notna(row.close)]


def rank_stats(rank, size):
    return {
        "rank": rank,
        "size": size,
        "quintile": max(1, 5 - (rank - 1) * 5 // size),
        "percentile": 100 * (size - rank + 1) / size,
    }


def market_context(day, descriptions=None):
    context = dict(descriptions or {})
    for symbol, features in feature_context(day).items():
        context[symbol] = {**context.get(symbol, {}), **{k: v for k, v in features.items() if v is not None}}
    return context


def ranking_rows(cohort, context=None, snapshot=None):
    metadata, _, frame = snapshot or load()
    rank_column = "return_rank_liquid" if cohort == "liquid" else "return_rank_full"
    ranked = frame.loc[frame[rank_column].notna()].sort_values(rank_column)
    count = len(ranked)
    context = market_context(metadata["market_date"], context)
    rows = []
    for _, row in ranked.iterrows():
        rank = int(row[rank_column])
        info = context.get(row.symbol, {})
        context_fields = ('close', 'close_date', 'turnover_value', 'ret_21d', 'ret_63d',
                          'vol_20d', 'vol_60d', 'delivery_pct', 'promoter_pct', 'fii_pct',
                          'turnover_percentile', 'ret_21d_percentile', 'ret_63d_percentile',
                          'vol_20d_percentile', 'vol_60d_percentile', 'delivery_pct_percentile',
                          'promoter_pct_percentile', 'fii_pct_percentile')
        rows.append({**{key: info.get(key) for key in context_fields},
                     "date": metadata["market_date"], "symbol": row.symbol, "name": info.get("name"),
                     "liquid": bool(row.liquid), **rank_stats(rank, count),
                     "rank_change": None, "prior_rank": None,
                     "return_ranking_score": value(row, "return_ranking_score")})
    return rows


def prediction(symbol, snapshot=None):
    metadata, manifest, frame = snapshot or load()
    symbol = symbol.upper()
    if symbol not in frame.index:
        return None
    row = frame.loc[symbol]
    engines = {}
    for engine, column in FIELDS.items():
        number = value(row, column)
        spec = manifest["engines"][engine]
        engines[engine] = {"status": "available" if number is not None else "unavailable",
                           "value": number, "unit": spec["output_units"],
                           "horizon_sessions": spec["horizon_sessions"],
                           "artifact_sha256": spec["sha256"],
                           "event_threshold_pct": (spec.get("calibration") or {}).get("event_threshold_pct")}
    return {"symbol": symbol, "market_date": metadata["market_date"],
            "snapshot_id": metadata["snapshot_id"], "release_version": metadata["model_release_version"],
            "qualification": "release_candidate_prospective_pending", "liquid": bool(row.liquid),
            "engines": engines,
            "ranking": {"score": value(row, "return_ranking_score"),
                        "full_rank": None if pd.isna(row.return_rank_full) else int(row.return_rank_full),
                        "liquid_rank": None if pd.isna(row.return_rank_liquid) else int(row.return_rank_liquid)}}
