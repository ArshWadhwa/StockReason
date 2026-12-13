"""Verified local artifact adapters for the daily risk ledger."""
from functools import cached_property
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from scripts.quant_integration.daily_risk_ledger import (
    HORIZONS, LOCK, ROOT, UTC, check, datetime, module_record, read, timestamp, under,
)
sys.path[:0] = [str(ROOT / "scripts/quant_followup"), str(ROOT / "scripts/risk_accuracy")]
from calibration_review import extended
from benchmark import design, forecasts
from src.modules.common.data_loader import PANEL
from src.modules.common.market import future_vol, har_inputs, regression_moments, returns, trailing_vol
from src.modules.delivery_churn import targets as delivery
from src.modules.downside_conformal_var import evaluate as downside
from src.modules.downside_conformal_var.baselines import normal_floor
from src.modules.liquidity_regime import targets as liquidity

ORIGINAL = "2026-12-11"
RECORDS = {
    "volatility_huber_range": ("range", "range_log_huber", ("original", "vol60", "range_log_mse"), None),
    "volatility_yz": ("yz", "yz_target_forecast", (), None),
    "gap_1d": ("gap1", "stress_model", ("control", "calibrated_persistence"), -.02),
    "gap_21d": ("gap21", "structural_model", ("persistence", "calibrated_persistence"), None),
    "beta_60d": ("beta60", "robust_features", ("original", "calibrated_persistence"), 1.0),
    "beta_126d": ("beta126", "robust_features", ("original", "calibrated_persistence"), 1.0),
}


class Inputs:
    def __init__(self, accepted, private):
        self.accepted = accepted
        self.private = private
        self.frozen = read(LOCK)
        check(PANEL, self.frozen["canonical_sha256"])
        for name, expected in self.frozen["models"].items():
            check(under(private, name), expected)
        self.liq = read(private / "models/liquidity/manifest.json")
        self.floor = read(private / "raw_downside_model/manifest.json")
        self.downside_baseline = read(private / "models/downside/manifest.json")
        if self.liq["training_panel_sha256"] != self.frozen["canonical_sha256"] or (
            self.floor["training_panel_sha256"] != self.frozen["canonical_sha256"]
        ):
            raise ValueError("Model baselines disagree on the frozen training panel")

    @cached_property
    def panel(self):
        panel, source = extended()
        if any(source[k] != v for k, v in self.accepted.source.items()):
            raise ValueError("Accepted inputs changed during ledger execution")
        return panel

    @cached_property
    def selected(self):
        return self.panel.day == self.panel.day.max()

    def model_hashes(self, *names):
        return {name: self.frozen["models"][name] for name in names}

    def archived(self, name):
        entry = self.frozen["imports"][name]
        path = check(under(self.private, entry["path"]), entry["sha256"])
        data = read(path)
        source = data["source"]
        if source["as_of"] != self.accepted.day or any(source[k] != v for k, v in self.accepted.source.items()):
            raise ValueError(f"Archived {name} scores disagree with the accepted snapshot")
        if "lock_file" in source:
            check(under(ROOT, source["lock_file"]), source["lock_sha256"])
        if "ohlc_provenance" in source:
            check(under(ROOT, source["ohlc_provenance"]), source["ohlc_provenance_sha256"])
        return data, {**self.accepted.source, "original_receipt_sha256": entry["sha256"]}

    def make(self, name, rows, *, model_hashes=None, threshold=None, archived=None):
        capture, source = datetime.now(UTC), self.accepted.source
        if archived is not None:
            original, source = archived
            capture = timestamp(original["captured_at"])
        return module_record(name, rows, source, self.accepted.cutoff, capture,
                             self.accepted.sessions[self.accepted.sessions.index(self.accepted.day):],
                             model_hashes=model_hashes, threshold=threshold)

    def by_symbol(self, values):
        return dict(zip(self.panel.raw.symbol[self.selected], values[self.selected], strict=True))

    def from_archive(self, records):
        original = self.archived("delivery")
        # This receipt's verified lock pins the estimator recipe, feature order, and benchmark.
        # The 11 Dec model weights were not serialized.
        cutoff = original[0]["rows"][0]["forward_delivery_share_cutoff_pct"]
        volume = self.by_symbol(self.panel.raw.vol_ratio_20d.to_numpy())
        trailing_share = self.by_symbol(delivery.targets(self.panel)[1])
        rows = []
        for row in original[0]["rows"]:
            symbol = row["symbol"]
            p = row["settlement_delivery_heavy_probability"]
            ratio = float(volume[symbol]) if np.isfinite(volume[symbol]) else None
            rows.append({"symbol": symbol, "prediction": p, "volume_ratio": ratio,
                         "breakout_watch": (ratio >= 2 and p < .5) if ratio is not None else None,
                         "baselines": {"persistence": float(trailing_share[symbol] >= cutoff)}})
        records["delivery_churn"] = self.make("delivery_churn", rows, threshold=cutoff, archived=original)

        original = self.archived("risk")
        vol60 = self.by_symbol(trailing_vol(self.panel, 60))
        rows = [{"symbol": r["symbol"], "prediction": r["forecast_daily_rms_return"],
                 "volatility_rank": int(r["volatility_rank_high_to_low"]),
                 "baselines": {"vol60": float(vol60[r["symbol"]])}} for r in original[0]["rows"]]
        records["pairwise_risk_ranking"] = self.make("pairwise_risk_ranking", rows, archived=original)

        # This is the exact original liquidity receipt; verify equivalence with the saved control weights.
        original = self.archived("liquidity_original")
        saved = {row["symbol"]: row["high_impact_probability"] for row in original[0]["rows"]}
        model = records["liquidity_regime"]
        if saved.keys() != {row["symbol"] for row in model["rows"]} or any(
            not np.isclose(row["prediction"], saved[row["symbol"]], rtol=0, atol=1e-12) for row in model["rows"]
        ):
            raise ValueError("Frozen liquidity control differs from the verified prototype")
        for row in model["rows"]:
            row["prediction"] = saved[row["symbol"]]
        records["liquidity_regime"] = self.make("liquidity_regime", model["rows"],
                                                threshold=model["threshold"], model_hashes=model["model_sha256"],
                                                archived=original)

        original = self.archived("accuracy")
        liquidity_rows = original[0]["modules"]["liquidity"]
        model = records["liquidity_challenger"]
        saved = {row["symbol"]: row["challenger"] for row in liquidity_rows["rows"]}
        if liquidity_rows["model_manifest_sha256"] != self.frozen["models"]["models/liquidity/manifest.json"] or (
            saved.keys() != {row["symbol"] for row in model["rows"]}
            or any(not np.isclose(row["prediction"], saved[row["symbol"]], rtol=0, atol=1e-12) for row in model["rows"])
        ):
            raise ValueError("Frozen liquidity challenger differs from the original receipt")
        for row in model["rows"]:
            row["prediction"] = saved[row["symbol"]]
        records["liquidity_challenger"] = self.make("liquidity_challenger", model["rows"], threshold=model["threshold"],
                                                   model_hashes=model["model_sha256"], archived=original)

        original = self.archived("floor")
        model = records["raw_downside_floor"]
        if original[0]["model_sha256"] != self.floor["sha256"] or (
            original[0]["model_manifest_sha256"] != self.frozen["models"]["raw_downside_model/manifest.json"]
        ):
            raise ValueError("Raw floor receipt disagrees with its frozen artifact")
        original_rows = {r["symbol"]: r["return_floor"] for r in original[0]["rows"]}
        if original_rows.keys() != {row["symbol"] for row in model["rows"]} or any(
            not np.isclose(row["prediction"], original_rows[row["symbol"]], rtol=0, atol=1e-12)
            for row in model["rows"]
        ):
            raise ValueError("Raw floor artifact disagrees with the original scores")
        records["raw_downside_floor"] = self.make("raw_downside_floor", model["rows"],
                                                  model_hashes=model["model_sha256"], archived=original)
        for key, (receipt, prediction, baselines, threshold) in RECORDS.items():
            original = self.archived(receipt)
            if not original[0]["rows"]:
                continue
            if key == "gap_21d":
                threshold = self.frozen["gap_21d_training_threshold"]
            if key == "volatility_yz":
                dates = self.panel.sessions[-21:].strftime("%Y-%m-%d").tolist()
                yz_base = self.ohlc_targets(key, dates)
            else:
                yz_base = {}
            rows = [{"symbol": r["symbol"], "prediction": r[prediction],
                     "baselines": ({name: r[name] for name in baselines} |
                                   ({"yang_zhang_persistence": yz_base[r["symbol"]]}
                                    if r["symbol"] in yz_base else {}))} for r in original[0]["rows"]]
            records[key] = self.make(key, rows, threshold=threshold, archived=original)

    def capture(self):
        records = {}
        panel = self.panel
        liquidity_inputs = design(panel, "liquidity")
        mask = self.selected & np.isfinite(liquidity_inputs[3])
        if mask.any():
            _, scores = forecasts("liquidity", self.private / "models", liquidity_inputs, mask)
            for module, score in (("liquidity_regime", "control"), ("liquidity_challenger", "challenger")):
                baseline = ("calibrated_persistence", "persistence", "logistic")
                if module == "liquidity_challenger":
                    baseline += ("control",)
                model = self.model_hashes("models/liquidity/manifest.json", f"models/liquidity/{score}.txt")
                if module == "liquidity_challenger":
                    model.update(self.model_hashes("models/liquidity/control.txt"))
                rows = [{"symbol": symbol, "prediction": float(scores[score][i]),
                         "baselines": {key: float(scores[key][i]) for key in baseline}}
                        for i, symbol in enumerate(panel.raw.symbol[mask])]
                records[module] = self.make(module, rows, threshold=self.liq["limit"], model_hashes=model)

        vol60, har = trailing_vol(panel, 60), har_inputs(panel)
        mask = self.selected & np.isfinite(vol60) & np.isfinite(har).all(axis=1)
        if mask.any():
            features = downside.features(panel)
            if list(features) != self.floor["feature_order"]:
                raise ValueError("Frozen raw floor feature order changed")
            path = self.private / "raw_downside_model/model.txt"
            pred = lgb.Booster(model_file=str(path)).predict(features.loc[mask], num_threads=1)
            h = self.downside_baseline["har"]
            har60 = np.sqrt(np.maximum(har[mask] @ h["weights"] + h["intercept"], 1e-8))
            rows = [{"symbol": symbol, "prediction": float(value),
                     "baselines": {"vol60_normal": float(normal), "har_normal": float(har_value)}}
                    for symbol, value, normal, har_value in zip(panel.raw.symbol[mask], pred,
                                normal_floor(vol60[mask], 21), normal_floor(har60, 21), strict=True)]
            records["raw_downside_floor"] = self.make("raw_downside_floor", rows,
                           model_hashes=self.model_hashes("raw_downside_model/model.txt", "raw_downside_model/manifest.json",
                                                         "models/downside/manifest.json"))
        if self.accepted.day == ORIGINAL:
            self.from_archive(records)
        missing = {key: "No reusable frozen model artifact for this date" for key in HORIZONS if key not in records}
        for key in ("liquidity_regime", "liquidity_challenger", "raw_downside_floor"):
            if key in missing:
                missing[key] = "No eligible input rows for this frozen model"
        if self.accepted.day == ORIGINAL:
            for key in ("beta_60d", "beta_126d"):
                if key in missing:
                    missing[key] = "The original archived receipt contains zero eligible rows"
        return {"schema_version": 1, "snapshot_date": self.accepted.day,
                "snapshot_sha256": self.accepted.manifest_hash, "modules": records, "unavailable": missing}

    @cached_property
    def available_outcome_tape(self):
        return self.accepted.verified("tape")

    def outcome(self, key, start, end):
        if key == "raw_downside_floor":
            fields = ["symbol", "target_return_nominal_21d"]
            rows = pd.read_parquet(self.available_outcome_tape, columns=fields,
                                   filters=[("date", "==", pd.Timestamp(start)),
                                            ("target_realization_date_21d", "==", pd.Timestamp(end))])
            if rows.symbol.duplicated().any():
                raise ValueError("Duplicate outcome tape symbol")
            return dict(zip(rows.symbol, rows[fields[1]], strict=True))
        if key in {"volatility_yz", "gap_1d", "gap_21d"}:
            dates = self.accepted.sessions
            window = dates[dates.index(start)+(key!="gap_1d"):dates.index(end)+1]
            return self.ohlc_targets(key, window)
        return self.by_date(start, self.target_array(key))

    def by_date(self, day, array):
        mask = self.panel.day == self.panel.sessions.get_loc(pd.Timestamp(day))
        return dict(zip(self.panel.raw.symbol[mask], array[mask], strict=True))

    def target_array(self, key):
        if not hasattr(self, "_targets"):
            self._targets = {}
        group = "liquidity_regime" if key == "liquidity_challenger" else (
            "pairwise_risk_ranking" if key == "volatility_huber_range" else key)
        if group not in self._targets:
            if group == "liquidity_regime":
                target = liquidity.targets(self.panel)[0]
            elif group == "delivery_churn":
                target = delivery.targets(self.panel)[0]
            elif group == "pairwise_risk_ranking":
                target = self.panel.vector(future_vol(self.panel, 21))
            else:
                target = self.panel.vector(regression_moments(returns(self.panel), self.panel.market(),
                                                              HORIZONS[group], future=True)[0])
            self._targets[group] = target
        return self._targets[group]

    def ohlc_targets(self, key, dates):
        if not self.accepted.vendor:
            return {}
        provenance = read(self.accepted.vendor)["files"]
        frames, actions = [], []
        for year in sorted({day[:4] for day in dates}):
            quote, action = f"nse/year={year}/nse_{year}.parquet", f"actions/nse_{year}.parquet"
            if quote not in provenance or action not in provenance:
                return {}
            base = self.accepted.vendor.parent
            frames.append(pd.read_parquet(check(under(base, quote), provenance[quote]["sha256"]),
                          columns=["date", "symbol", "isin", "open", "prev_close", "close", "high", "low"],
                          filters=[("series", "==", "EQ"), ("date", "in", [pd.Timestamp(d) for d in dates])]))
            actions.append(pd.read_parquet(check(under(base, action), provenance[action]["sha256"]),
                                           columns=["ex_date", "symbol"]))
        quotes = pd.concat(frames)
        quotes["date"] = pd.to_datetime(quotes.date)
        if quotes.duplicated(["date", "symbol"]).any():
            raise ValueError("Duplicate verified OHLC quotes")
        events = pd.concat(actions).dropna().drop_duplicates().rename(columns={"ex_date": "date"})
        events["date"] = pd.to_datetime(events.date)
        quotes = quotes.merge(events.assign(action=True), on=["date", "symbol"], how="left", validate="one_to_one")
        action_free = quotes.action.isna()
        prev, op, close, hi, lo = (quotes[k] for k in ("prev_close", "open", "close", "high", "low"))
        if key == "gap_1d":
            first = quotes[quotes.date.eq(pd.Timestamp(dates[0]))].set_index("symbol")["isin"]
            same = quotes["isin"].notna() & quotes["isin"].ne("") & quotes["isin"].eq(quotes.symbol.map(first))
            mask = same & action_free & prev.gt(0) & op.gt(0) & quotes.date.eq(pd.Timestamp(dates[-1]))
            return dict(zip(quotes.symbol[mask], (op[mask]/prev[mask]-1), strict=True))
        valid = action_free & prev.gt(0) & lo.gt(0) & hi.ge(np.maximum(op, close)) & lo.le(np.minimum(op, close))
        q = quotes.loc[valid, ["symbol"]].copy()
        q["over"] = np.log(op[valid]/prev[valid])
        q["intra"] = np.log(close[valid]/op[valid])
        q["rs"] = np.log(hi[valid]/op[valid])*np.log(hi[valid]/close[valid]) + np.log(lo[valid]/op[valid])*np.log(lo[valid]/close[valid])
        stats = q.groupby("symbol").agg(n=("over", "size"), over=("over", "var"),
                                        intra=("intra", "var"), rs=("rs", "mean"))
        hit = stats.n.eq(len(dates))
        if key == "gap_21d":
            squared = q.assign(over=q.over**2, intra=q.intra**2).groupby("symbol")[["over", "intra"]].sum()
            total = squared.sum(axis=1)
            return (squared.over/total).where(hit & total.gt(0)).dropna().to_dict()
        k = .34/(1.34+(len(dates)+1)/(len(dates)-1))
        return np.sqrt((stats.over+k*stats.intra+(1-k)*stats.rs).clip(lower=0)).where(hit).dropna().to_dict()
