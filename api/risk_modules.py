"""Read only the local production slice of the prospective risk ledger."""
from functools import lru_cache
import math
import os
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.dashboard import Cohort, ROOT, DashboardUnavailable, _store, current_ranking
from scripts.quant_integration.daily_risk_ledger import OUTPUT, PRODUCTION, check, digest, read

router = APIRouter(prefix="/api/v2")
QUANT = ROOT / "results/quant_modules"
DEFINITION = "Risk estimates captured from accepted local snapshots. Historical measurements are dated separately."
SCORES = {
    "delivery_churn": "settlement_delivery_probability",
    "liquidity_regime": "liquidity_probability",
    "pairwise_risk_ranking": "daily_rms_return",
    "raw_downside_floor": "raw_return_floor",
}
BADGES = {
    "delivery_churn": "Verified core", "liquidity_regime": "Verified probability gauge",
    "pairwise_risk_ranking": "Verified core", "raw_downside_floor": "Forward validation",
    "portfolio_risk_budget": "Descriptive comparison",
}
DEFERRED = [
    ("Market-driven R²", "Rejected. Calibrated Brier skill +0.31%, with a 95% interval of −5.45% to +8.18%.",
     "docs/quant_modules/risk_probability_evidence.json", "Quantitative benchmark review"),
    ("Market beta", "Appendix only. Calibrated Brier skill +2.84%, with a 95% interval of −1.45% to +8.32%.",
     "docs/quant_modules/risk_probability_evidence.json", "Quantitative benchmark review"),
    ("Overnight gap alerts", "Alerts off. The original model scored 0.6972 ROC-AUC and +4.05% Brier skill. The alert detected 3.65% of new gaps, versus 2.89% for the challenger.",
     "results/quant_modules/followup/FOLLOWUP_REPORT.md", "ed9ab78"),
    ("Filing materiality", "Failed the 0.010 average-precision gain gate. Original headline gain +0.0045; later text stack +0.00877. The archive has 139,757 date-ambiguous timestamps and zero verified local historical PDFs.",
     "results/quant_modules/integration/INTEGRATION_REPORT.md", "c9d7b6c"),
    ("Static and rolling conformal shifts", "Overall historical coverage of 82.59%–87.37% fell below the frozen 89%–91% band; pinball loss exceeded the raw floor in each variant.",
     "results/quant_modules/followup/downside.json", "results/quant_modules/VERIFICATION_REPORT.md"),
]


def document(path, data, first, last):
    return {"source": path, "data": data, "first": first, "last": last}


@lru_cache(maxsize=1)
def evidence():
    recheck = read(ROOT / "docs/quant_modules/risk_probability_evidence.json")["modules"]

    def probability(name):
        source = f"results/quant_modules/{name}.json"
        report = read(ROOT / source)
        reference = recheck[name]
        m = report["metrics"]
        b = reference["metrics"]
        values = {"brier_skill": 1-b["model"]["brier"]/b["calibrated_persistence"]["brier"],
                  "skill_interval": reference["skill_block_95"], "roc_auc": m["model"]["roc_auc"],
                  "accuracy": m["model"]["accuracy"], "persistence_accuracy": m["persistence"]["accuracy"]}
        if name == "delivery_churn":
            counts = report["breakouts"]
            values.update(breakout_precision=counts["matched"]/counts["flagged"],
                          breakout_recall=counts["matched"]/counts["realized"], delivery_cutoff=report["threshold"])
        return document(source, values, report["split"]["test"]["first"], report["split"]["test"]["last"])

    risk = read(QUANT / "pairwise_risk_ranking.json")
    volatility = risk["risk_metrics"]
    research = read(ROOT / "docs/quant_modules/risk_first_research.json")
    floors = read(QUANT / "followup/downside.json")["evidence"]["historical_exploratory"]
    floor = floors["metrics"]["raw"]
    portfolio = read(QUANT / "portfolio_risk_budget.json")
    groups = [{"group": key, "windows": g["n"], "single_mae": g["mean_single_stock_absolute_error"],
               "sample_mae": g["metrics"]["sample"]["mae"], "model_mae": g["metrics"]["model"]["mae"]}
              for key, g in portfolio["groups"].items()]
    return {
        "badges": BADGES,
        "delivery": probability("delivery_churn"), "liquidity": probability("liquidity_regime"),
        "volatility": document("results/quant_modules/pairwise_risk_ranking.json",
            {"model_accuracy": volatility["model"]["pairwise_accuracy"], "tau": volatility["model"]["kendall_tau"],
             "trailing_accuracy": volatility["vol60"]["pairwise_accuracy"],
             "model_hard_accuracy": volatility["model"]["hard_pair_accuracy"],
             "trailing_hard_accuracy": volatility["vol60"]["hard_pair_accuracy"],
             "matched_return_accuracy": risk["return_metrics"]["return_model"]["pairwise_accuracy"]},
            risk["split"]["test"]["first"], risk["split"]["test"]["last"]),
        "floor": document("results/quant_modules/followup/downside.json",
            {"coverage": floor["coverage"], "quartile_coverage": [x["coverage"] for x in floor["quartiles"].values()],
             "pinball": floor["pinball"], "mean_width": floor["mean_floor_width"], "rows": floors["span"]["rows"],
             "target_coverage": .90, "har_width": floors["metrics"]["har_normal"]["mean_floor_width"],
             "vol60_width": floors["metrics"]["vol60_normal"]["mean_floor_width"],
             "har_pinball": floors["metrics"]["har_normal"]["pinball"],
             "vol60_pinball": floors["metrics"]["vol60_normal"]["pinball"]},
            floors["span"]["first"], floors["span"]["last"]),
        "portfolio": document("results/quant_modules/portfolio_risk_budget.json", groups,
                             portfolio["windows"]["test"][0], portfolio["windows"]["test"][-1]),
        "deferred": [{"module": name, "reason": reason, "source": source, "reference": ref}
                     for name, reason, source, ref in DEFERRED],
        "research": research,
        "probability_source": "docs/quant_modules/risk_probability_evidence.json",
    }


def local_scores(folder, expected_date, snapshot_hash, symbols=None):
    status = read(folder / "forward_status.json")
    if status["available_through"] != expected_date or status["snapshot_sha256"] != snapshot_hash:
        raise ValueError("Risk ledger is awaiting scores for the dashboard snapshot")
    file = folder / "receipts" / f"{expected_date}.json"
    receipt = read(check(file, status["current_receipt_sha256"]))
    if receipt["snapshot_date"] != expected_date or receipt["snapshot_sha256"] != snapshot_hash:
        raise ValueError("Score receipt and accepted snapshot disagree")
    output = {}
    indexed = {}
    for name in PRODUCTION:
        indexed[name] = set()
        module = receipt["modules"].get(name)
        if module is None:
            continue
        for row in module["rows"]:
            symbol, score = row["symbol"], row["prediction"]
            if (not isinstance(symbol, str) or not symbol or symbol in indexed[name] or not math.isfinite(score)
                    or (name in PRODUCTION[:2] and not 0 <= score <= 1)
                    or (name == PRODUCTION[2] and score < 0)):
                raise ValueError("Invalid score or duplicate risk ticker")
            indexed[name].add(symbol)
            if symbols is not None and symbol not in symbols:
                continue
            target = output.setdefault(symbol, {"symbol": symbol, **dict.fromkeys(SCORES.values()),
                "volatility_rank": None, "breakout_watch": None, "volume_ratio": None})
            target[SCORES[name]] = score
            if name == "delivery_churn":
                target.update(breakout_watch=row["breakout_watch"], volume_ratio=row["volume_ratio"])
            elif name == "pairwise_risk_ranking":
                target["volatility_rank"] = row["volatility_rank"]

    # Check the eligibility cohort before applying the optional Liquid 400 filter.
    verified_alignment = (bool(indexed["delivery_churn"]) and
                          indexed["delivery_churn"] == indexed["liquidity_regime"] and
                          bool(indexed["pairwise_risk_ranking"]) and
                          indexed["pairwise_risk_ranking"] == indexed["raw_downside_floor"] and
                          indexed["pairwise_risk_ranking"] <= indexed["delivery_churn"])
    rows = sorted(output.values(), key=lambda row: row["symbol"])
    for row in rows:
        row["missing_lookback"] = bool(verified_alignment and row["volatility_rank"] is None)
    current = next(item for item in status["receipts"] if item["snapshot_date"] == expected_date)["modules"]
    floor = status["modules"]["raw_downside_floor"]
    floor_current = current.get("raw_downside_floor")
    return {"rows": rows, "badges": BADGES, "current_receipt_sha256": status["current_receipt_sha256"], "lookback_count": sum(row["missing_lookback"] for row in rows),
            "volatility_rank_size": len(indexed["pairwise_risk_ranking"]),
            "breadth_count": sum(row["settlement_delivery_probability"] is not None and
                                 row["liquidity_probability"] is not None for row in rows),
            "joint_risk_count": sum(row["daily_rms_return"] is not None and
                                    row["raw_return_floor"] is not None for row in rows),
            "module_availability": {name: name in receipt["modules"] for name in PRODUCTION},
            "forward": {"first_receipt_at_ist": floor["first_receipt_at_ist"],
                        "sessions_matured": floor_current["sessions_matured"] if floor_current else None,
                        "horizon_sessions": floor_current["horizon_sessions"] if floor_current else None,
                        "non_overlapping_matured_windows": floor["non_overlapping_matured_windows"],
                        "minimum_windows_for_review": status["minimum_windows_for_review"],
                        "available_through": status["available_through"]}}


@router.get("/risk-modules")
def risk_modules(request: Request, cohort: Cohort = "full"):
    try:
        store = _store(request)
        manifest = store.verified()
        folder = Path(os.environ.get("STOCKREASON_RISK_LEDGER", OUTPUT))
        symbols = {r["symbol"] for r in current_ranking(store, cohort)[1]} if cohort == "liquid" else None
        data = local_scores(folder, manifest["as_of"], digest(store.bundle / "manifest.json"), symbols)
        return JSONResponse({"status": "available", "as_of": manifest["as_of"],
                             "source": ["Accepted snapshot", "Local prospective risk ledger"],
                             "definition": DEFINITION, "data": data}, headers={"Cache-Control": "no-store"})
    except (OSError, ValueError, KeyError, TypeError, StopIteration, DashboardUnavailable):
        return JSONResponse({"status": "unavailable", "as_of": None, "source": ["Local prospective risk ledger"],
                             "definition": DEFINITION,
                             "reason": "Verified risk scores are unavailable for this snapshot."}, status_code=503)


@router.get("/risk-evidence")
def risk_evidence():
    try:
        data = evidence()
        return {"status": "available", "as_of": data["floor"]["last"],
                "source": ["results/quant_modules", data["probability_source"]],
                "definition": "Retrospective risk diagnostics. Each comparison carries its own test dates.", "data": data}
    except (OSError, ValueError, KeyError):
        return JSONResponse({"status": "unavailable", "as_of": None, "source": ["results/quant_modules"],
                             "definition": "Retrospective risk diagnostics.",
                             "reason": "Saved risk comparisons are unavailable."}, status_code=503)
