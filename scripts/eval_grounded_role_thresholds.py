"""Test frozen pilot thresholds on the remaining source-grounded claims."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from conditional_residual_retrieval import file_sha, load, save


def balance(row, threshold):
    return (int(row["supported_score"] > threshold) + int(row["unsupported_score"] <= threshold)) / 2


def fit_threshold(rows):
    values = sorted({row[f] for row in rows for f in ("supported_score","unsupported_score")})
    if not values or not all(map(isfinite,values)):
        raise ValueError("Expected finite pilot scores")
    candidates = {0., float(np.nextafter(values[0],-np.inf)), values[-1]}
    candidates.update((a+b)/2 for a,b in zip(values,values[1:]))
    best = max(candidates,key=lambda t:(mean(balance(r,t) for r in rows),-abs(t),-t))
    return dict(threshold=best, cases=len(rows), default_accuracy=mean(balance(r,0.) for r in rows),
                fitted_accuracy=mean(balance(r,best) for r in rows))


def freeze(args):
    pilot = [load(path) for path in args.pilot_scores]
    if len({p["model_sha256"] for p in pilot}) != 1:
        raise ValueError("The pilot thresholds must share one checkpoint")
    arms = {name: value["rows"] for p in pilot for name,value in p["arms"].items()}
    if len(arms) != 3 or {len(rows) for rows in arms.values()} != {13}:
        raise ValueError("Use all three original 13-pair pilot controls")
    roles = {(r["domain"],r["qid"],r["docid"]) for r in next(iter(arms.values()))}
    if any(roles != {(r["domain"],r["qid"],r["docid"]) for r in rows} for rows in arms.values()):
        raise ValueError("Pilot arms have different source claims")
    frozen = dict(model_sha256=pilot[0]["model_sha256"], pilot_rows=sorted(roles),
                  rule="Maximum pilot balanced accuracy, ties closest to zero then lower threshold",
                  calibration={name:fit_threshold(rows) for name,rows in arms.items()},
                  pilot_fingerprints=[file_sha(p) for p in args.pilot_scores])
    save(args.output,frozen)
    print({name:c["threshold"] for name,c in frozen["calibration"].items()},flush=True)


def interval(grouped):
    blocks = np.array([(sum(rows), len(rows)) for rows in grouped.values()])
    if not len(blocks):
        raise ValueError("Need an evaluated component")
    rng = np.random.default_rng(20261213)
    weights = rng.integers(0,len(blocks),size=(10000,len(blocks)))
    totals = blocks[weights].sum(axis=1)
    return np.quantile(totals[:,0]/totals[:,1],[.025,.975]).tolist()


def summarize(rows, threshold):
    components = defaultdict(list)
    for row in rows:
        components[row["component"]].append(balance(row,threshold)-balance(row,0.))
    return dict(
        rows=len(rows), components=len(components), strict_pairs=sum(r["supported_score"]>r["unsupported_score"]
                                                                  for r in rows),
        tied_pairs=sum(r["supported_score"]==r["unsupported_score"] for r in rows),
        accuracy_default=mean(balance(r,0.) for r in rows),
        accuracy_fitted=mean(balance(r,threshold) for r in rows),
        supported_accepted_default=sum(r["supported_score"]>0 for r in rows),
        unsupported_accepted_default=sum(r["unsupported_score"]>0 for r in rows),
        supported_accepted_fitted=sum(r["supported_score"]>threshold for r in rows),
        unsupported_accepted_fitted=sum(r["unsupported_score"]>threshold for r in rows),
        paired_component_interval=interval(components))


def score(args):
    calibrated, measured = map(load,(args.thresholds,args.measured))
    if calibrated["model_sha256"] != measured["model_sha256"]:
        raise ValueError("Pilot calibration does not match this checkpoint")
    reports = {}
    for name, arm in measured["arms"].items():
        rows = arm["rows"]
        if len(rows) != 26:
            raise ValueError("The full second review block is required")
        if set(map(tuple,calibrated["pilot_rows"])) & {(r["domain"],r["qid"],r["docid"]) for r in rows}:
            raise ValueError("The pilot and follow-up contain the same claim source")
        strict = [r for r in rows if not any(r["pilot_overlap"].values())]
        boundary = calibrated["calibration"][name]["threshold"]
        reports[name] = dict(all=summarize(rows,boundary), strict=summarize(strict,boundary))
    save(args.output,dict(reports=reports,thresholds_sha256=file_sha(args.thresholds),
                          measured_sha256=file_sha(args.measured)))
    for name,result in reports.items():
        print(name,result["strict"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage",required=True)
    init = modes.add_parser("freeze")
    init.add_argument("--pilot-scores",type=Path,nargs=2,required=True)
    test = modes.add_parser("score")
    test.add_argument("--thresholds",type=Path,required=True)
    test.add_argument("--measured",type=Path,required=True)
    for mode in (init,test):
        mode.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    {"freeze":freeze,"score":score}[args.stage](args)
