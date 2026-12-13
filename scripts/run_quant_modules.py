"""Execute standalone offline benchmarks with independent memory lifetimes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.modules.common.cli import save

MODULES = ("liquidity_regime", "delivery_churn", "downside_conformal_var", "beta_regime",
           "factor_r2_regime", "pairwise_risk_ranking", "portfolio_risk_budget")
REGIMES = {"liquidity_regime", "delivery_churn", "beta_regime", "factor_r2_regime"}


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def num(value):
    return "—" if value is None else f"{value:.4f}"


def table_row(name, data):
    if name in REGIMES:
        all_metrics = data["metrics"]
        m = all_metrics["model"]
        other = max(v["accuracy"] for k,v in all_metrics.items() if k!="model")
        lift = m["transition_accuracy"] - max(v["transition_accuracy"] for k,v in all_metrics.items() if k!="model")
        return pct(m["accuracy"]), pct(other), num(m["brier_skill"]), f"{100*lift:+.2f} pp on flips"
    if name == "pairwise_risk_ranking":
        m = data["risk_metrics"]["model"]
        refs = [v for k,v in data["risk_metrics"].items() if k!="model"]
        lift = m["hard_pair_accuracy"] - max(v["hard_pair_accuracy"] for v in refs)
        return f"{pct(m['pairwise_accuracy'])} / τ {num(m['kendall_tau'])}", pct(max(v["pairwise_accuracy"] for v in refs)), num(
            data["high_risk_event"]["metrics"]["model"]["brier_skill"]), f"{100*lift:+.2f} pp on hard pairs"
    groups = list(data["groups"].values())
    coverage = [group["metrics"]["model"]["budgets"]["0.9"]["coverage"] for group in groups]
    coverage = [value for value in coverage if value is not None]
    event = [group["high_risk_event"]["metrics"] for group in groups]
    brier = [value["model"]["brier_skill"] for value in event if value["model"]["brier_skill"] is not None]
    flips = [value["model"]["transition_accuracy"] for value in event
             if value["model"]["transition_accuracy"] is not None]
    return ((f"{pct(min(coverage))} to {pct(max(coverage))} coverage" if coverage else "Unavailable"),
            "Sample covariance and trailing history",
            f"{num(min(brier))} to {num(max(brier))}" if brier else "Unavailable",
            f"{pct(min(flips))} to {pct(max(flips))} on flips vs 0%" if flips else "Unavailable")


def report(results):
    lines = ["# Quantitative module verification", "",
             "The canonical panel supplied all inputs. Training ends in 2022, calibration uses 2023, and the untouched evaluation starts in 2024. The split excludes the final full horizon before each boundary. Each model uses every fifth eligible training session. Results use matched observations with complete targets. No hyperparameter choices used test results.",
             "",
             "| Module | Model score | Baseline score | Brier skill vs persistence | Transition or hard-pair lift | Verdict |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name,data in results.items():
        if name == "downside_conformal_var":
            event = data["downside_event"]["metrics"]["model"]
            fields = (pct(data["metrics"]["model"]["coverage"]), pct(data["metrics"]["har_normal"]["coverage"]),
                      num(event["brier_skill"]), pct(event["transition_accuracy"])+" on flips vs 0%")
        else:
            fields=table_row(name,data)
        lines.append("| "+" | ".join((name,*fields,"PASS" if data["passed"] else "FAIL"))+" |")
    lines += ["", "## Interpretation and limits", "",
              "- The full-horizon filters use the canonical exchange-session grid. Targets based on daily returns require each observation. Endpoint return uses today’s close as the denominator and the later close as the outcome.",
              "- The market regression uses the dated NIFTY return. The canonical VIX and ownership fields are excluded because their historical availability could not be established from the panel alone. Liquid 400 uses the trailing 60-session median traded value and requires complete history. Delivery zeros are excluded from delivery windows because the file cannot distinguish true zero delivery from unavailable delivery.",
              "- Price and return observations come from the saved panel. Unverified corporate-action effects and securities missing from the historical roster can affect the measured results. Portfolio results use equal weights on daily returns, with no fees, market impact or fills. The top-ranked basket uses trailing 21-session momentum. A portfolio with a missing outcome is counted and excluded without replacing constituents.",
              "- Volatility is daily root-mean-square return. The VaR floor refers to the complete 21-session return. Floor width is the downside distance from zero. The one-sided conformal order statistic uses the 2023 calibration data. Overlapping market observations and regime drift limit the coverage claim to an empirical evaluation.",
              "- A regime passes only if it beats every reported baseline on Brier loss and transition accuracy and matches or beats each on overall accuracy. VaR requires 89–91% overall coverage, 85–95% in each volatility quartile, lower pinball loss than both parametric baselines and a mean floor width at most the HAR width. Risk ranking requires better pairwise accuracy, hard-pair accuracy and Kendall tau than each baseline. The portfolio requires each size and formation rule to reach 85–92% for its 90% budget and to beat both baselines on MAE, RMSE and QLIKE. Continuous modules also require positive Brier skill and nonzero transition accuracy on their separately defined risk events.",
              "- A positive Brier skill score means the estimated event probabilities had lower squared error than hard persistence. PR-AUC is average precision. Simulated pair selection is seeded and prediction ties receive half credit. Days are averaged equally.", ""]
    for name,data in results.items():
        lines += [f"## {name}", ""]
        if "split" in data:
            for key, span in data["split"].items():
                lines.append(f"- {key.title()} from {span['first']} through {span['last']}, "
                             f"{span['sessions']:,} sessions and {span['rows']:,} stock-dates.")
            lines.append("")
        if name in REGIMES:
            for label,key in [("Full cohort","metrics"),("Liquid 400","liquid"),("Defensive/aggressive tails","tails"),("Liquid tails","liquid_tails")]:
                if key not in data: continue
                lines += [label,"","| Estimator | Rows | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier | Skill | Transition |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
                for model,m in data[key].items():
                    values=[model,str(m["rows"]),pct(m["accuracy"]),num(m["roc_auc"]),num(m["pr_auc"]),
                            f"{pct(m['precision_top_5pct'])} / {pct(m['recall_top_5pct'])}",num(m["macro_f1"]),
                            num(m["brier"]),num(m["brier_skill"]),pct(m["transition_accuracy"])]
                    lines.append("| "+" | ".join(values)+" |")
                lines.append("")
            if name == "beta_regime":
                lines += ["Model Brier skill against Vasicek shrinkage was "
                          f"{num(data['metrics']['model']['brier_skill_vs_vasicek'])} in the full universe "
                          f"and {num(data['liquid']['model']['brier_skill_vs_vasicek'])} in Liquid 400.", ""]
            if "breakouts" in data:
                b=data["breakouts"]
                lines += [f"Churn breakouts using {b['rule']}. Observed {b['realized']:,}, flagged {b['flagged']:,}, matched {b['matched']:,}.",""]
        elif name=="downside_conformal_var":
            lines += ["| Floor | Coverage | Q1 | Q2 | Q3 | Q4 | Pinball | Mean width | Median width |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for model,m in data["metrics"].items():
                values=[model,pct(m["coverage"]),*(pct(q["coverage"]) for q in m["quartiles"].values()),
                        num(m["pinball"]),pct(m["mean_floor_width"]),pct(m["median_floor_width"])]
                lines.append("| "+" | ".join(values)+" |")
        elif name=="pairwise_risk_ranking":
            lines += ["| Target | Estimator | Pair accuracy | Hard pair accuracy | Mean Kendall tau |",
                      "| --- | --- | ---: | ---: | ---: |"]
            for key in ("risk_metrics","return_metrics","drawdown_metrics"):
                for model,m in data[key].items():
                    lines.append(f"| {key} | {model} | {pct(m['pairwise_accuracy'])} | {pct(m['hard_pair_accuracy'])} | {num(m['kendall_tau'])} |")
        else:
            lines += ["| Portfolio | Estimator | Windows | MAE | RMSE | QLIKE | 85% budget | 90% budget | Single-stock MAE |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for group,g in data["groups"].items():
                for model,m in g["metrics"].items():
                    lines.append(f"| {group} | {model} | {g['n']} | {pct(m['mae'])} | {pct(m['rmse'])} | {num(m['qlike'])} | {pct(m['budgets']['0.85']['coverage'])} | {pct(m['budgets']['0.9']['coverage'])} | {pct(g['mean_single_stock_absolute_error']) if model=='model' else '—'} |")
        lines += ["",f"[Complete metrics and matched sample details]({name}.json)",""]
    lines += ["## Event metrics for the continuous forecasts", "",
              "These comparisons use a common risk threshold learned on training data. "
              "The event probability mapping uses the calibration period.", "",
              "| Event | Forecast | Accuracy | ROC-AUC | PR-AUC | Precision / recall at top 5% | Macro-F1 | Brier skill | Transition accuracy |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    event_results = {}
    if "downside_conformal_var" in results:
        event_results["Low 21-session return"] = results["downside_conformal_var"]["downside_event"]
    if "pairwise_risk_ranking" in results:
        event_results["High stock volatility"] = results["pairwise_risk_ranking"]["high_risk_event"]
    if "portfolio_risk_budget" in results:
        event_results.update({key: group["high_risk_event"]
                              for key, group in results["portfolio_risk_budget"]["groups"].items()})
    for label, event in event_results.items():
        for name, m in event["metrics"].items():
            fields = [label, name, pct(m["accuracy"]), num(m["roc_auc"]), num(m["pr_auc"]),
                      f"{pct(m['precision_top_5pct'])} / {pct(m['recall_top_5pct'])}",
                      num(m["macro_f1"]), num(m["brier_skill"]), pct(m["transition_accuracy"])]
            lines.append("| " + " | ".join(fields) + " |")
    lines.append("")
    passed = [name for name,d in results.items() if d["passed"]]
    lines += ["## Dashboard recommendation", "",
              ("The following modules cleared the reported gates and qualify for a separate dashboard integration review. "
               + ", ".join(passed) + ".") if passed else "None of the evaluated modules cleared all gates. Keep these results in research.", ""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=MODULES)
    parser.add_argument("--output", type=Path, default=ROOT/"results/quant_modules")
    args=parser.parse_args()
    destination=args.output.resolve()
    env=os.environ | {"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"4","PYTHONDONTWRITEBYTECODE":"1"}
    for name in (args.module,) if args.module else MODULES:
        start=monotonic()
        path=destination/f"{name}.json"
        subprocess.run([sys.executable, "-B", "-m", f"src.modules.{name}.run", "--output", str(path)],
                       cwd=ROOT, env=env, check=True)
        print(f"{name}: {monotonic()-start:.1f}s",flush=True)
    results={name:json.loads((destination/f"{name}.json").read_text()) for name in MODULES
             if (destination/f"{name}.json").is_file()}
    save(destination/"verification_summary.json",results)
    (destination/"VERIFICATION_REPORT.md").write_text(report(results))


if __name__ == "__main__":
    main()
