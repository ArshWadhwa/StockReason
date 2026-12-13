"""Generate a private HTML view from checksum verified research receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def receipt(folder, name):
    meta=read(folder/f"{name}.json")
    pointer=meta["ledger"]
    path=(folder/pointer["path"]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Receipt escaped its private folder")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pointer["sha256"]:
        raise ValueError("Receipt checksum mismatch")
    result=json.loads(raw)
    if len(result["rows"])!=pointer["rows"]:
        raise ValueError("Receipt row count mismatch")
    return result


def payload(input_folder, research, artifacts):
    sources={name:receipt(research,file) for name,file in
             {"delivery":"prototype_delivery","risk":"prototype_risk","liquidity":"liquidity"}.items()}
    dates={r["source"]["as_of"] for r in sources.values()}
    if len(dates)!=1:
        raise ValueError("Score receipts disagree on their market session")
    day=dates.pop()
    raw=read(input_folder/"raw_ledger"/f"{day}.json")
    frozen=read(input_folder/"raw_downside_model"/"manifest.json")
    if (raw["as_of"]!=day or raw["model_sha256"]!=frozen["sha256"]
            or raw["status"]!="forward_validation"):
        raise ValueError("Downside receipt disagrees with its frozen model")
    hashes={record["source"]["feature_sha256"] for record in (*sources.values(),raw)}
    if len(hashes)!=1:
        raise ValueError("Downside and prototype feature snapshots differ")
    rows={}
    for record, field, output in (
        (sources["delivery"],"settlement_delivery_heavy_probability","delivery"),
        (sources["risk"],"volatility_rank_high_to_low","risk"),
        (sources["liquidity"],"high_impact_probability","liquidity"),
        (raw,"return_floor","downside"),
    ):
        seen=set()
        for row in record["rows"]:
            symbol=row["symbol"]
            if symbol in seen:
                raise ValueError("Duplicate symbol within a score receipt")
            seen.add(symbol)
            rows.setdefault(symbol,{"symbol":symbol})[output]=row[field]
    base=read(artifacts/"delivery_churn.json")
    risk=read(artifacts/"pairwise_risk_ranking.json")["risk_metrics"]
    portfolio=read(artifacts/"portfolio_risk_budget.json")["groups"]["random_equal_weight_10"]
    return {"as_of":day,"captured_at":raw["captured_at"],"rows":list(rows.values()),"risk_count":len(sources["risk"]["rows"]),
            "delivery_cutoff":base["threshold"],
            "risk_accuracy":risk["model"]["pairwise_accuracy"],"risk_reference":risk["vol60"]["pairwise_accuracy"],
            "portfolio_errors":[portfolio["mean_single_stock_absolute_error"],
                                portfolio["metrics"]["sample"]["mae"],portfolio["metrics"]["model"]["mae"]],
            "portfolio_windows":portfolio["n"]}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--research",type=Path,required=True)
    cli.add_argument("--inputs",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--metrics",type=Path,default=Path("results/quant_modules"))
    args=cli.parse_args()
    data=payload(args.inputs,args.research,args.metrics)
    embedded=json.dumps(data,allow_nan=False).replace("<","\\u003c")
    template=Path(__file__).with_name("private_view.html").read_text()
    args.output.write_text(template.replace("__RESEARCH_PAYLOAD__",embedded))


if __name__=="__main__":
    main()
