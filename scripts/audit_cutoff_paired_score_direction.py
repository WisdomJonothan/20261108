"""Audit agreement and reversals between paired and pointwise source judgments."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input-lock","measured","pointwise","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start=perf_counter()
    lock,measured,reference = (load(p) for p in (args.input_lock,args.measured,args.pointwise))
    if (measured["identity"]["lock"] != file_sha(args.input_lock)
        or any(p["rows_sha256"] != digest(p["rows"]) for p in (measured,reference))
        or lock["roster_sha256"] != digest(lock["groups"])):
        raise ValueError("The frozen score banks changed")
    orig = {(r["dataset"],*key(r)):r["logits"] for r in reference["rows"]}
    layout = {(r["dataset"],*key(r)):r["pairs"] for rows in lock["groups"].values() for r in rows}
    panels = defaultdict(list)
    for row in measured["rows"]:
        panels[row["dataset"]].append(row)
    results = {}
    for name,rows in panels.items():
        stats, data = Counter(), defaultdict(list)
        for row in rows:
            q = (name,*key(row))
            direct = orig[q]
            source = row["scores"]["same_source"]
            for a,b in layout[q]["same_source"][::2]:
                original_gap, paired_gap = direct[a]-direct[b], source[a]-source[b]
                stats["pairs"]+=1
                stats["pointwise_ties"]+=original_gap==0
                stats["paired_ties"]+=paired_gap==0
                stats["strict_invert"]+=original_gap*paired_gap<0
                stats["strict_agree"]+=original_gap*paired_gap>0
                data["paired_margins"].append((original_gap,paired_gap))
            for arm,pairs in layout[q].items():
                for a,b in pairs:
                    data[arm].append((direct[a],direct[b],row["scores"][arm][a]))
        results[name]=dict(counts=dict(stats),margin_correlation=float(np.corrcoef(np.array(data.pop("paired_margins")).T)[0,1]),
                           pooled_score_correlation={arm:dict(target=float(mat[2,0]),comparison=float(mat[2,1]))
                                                     for arm,x in data.items() for mat in [np.corrcoef(np.array(x).T)]})
    save(args.output,dict(results=results,measured_sha256=file_sha(args.measured),
                          pointwise_sha256=file_sha(args.pointwise),wall_seconds=perf_counter()-start,
                          model_calls=0,prompt_tokens=0,gpu_seconds=0))
    print(results,flush=True)


if __name__=="__main__":
    main()
