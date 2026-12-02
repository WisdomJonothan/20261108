"""Regrade fixed ranks and resample questions that share annotated evidence together."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from confirm_reference_scale import load
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save


def audit(root,path,out):
    p=load(path)
    assert digest(p["rows"])==p["sha256"]
    gold=label_bank(p["rows"],None,root/"data/external_evidence_20261129","musique")
    cohorts=defaultdict(list)
    for r in p["rows"]:
        cohorts[r["cohort"]].append(r)
    results={}
    for cohort,rows in cohorts.items():
        parent=list(range(len(rows)))
        def find(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i
        seen={}
        for i,r in enumerate(rows):
            for doc in gold[r["domain"],r["qid"]]:
                if doc in seen:
                    a,b=find(i),find(seen[doc])
                    parent[a]=b
                else:
                    seen[doc]=i
        components=defaultdict(list)
        for i in range(len(rows)):
            components[find(i)].append(i)
        groups=list(components.values())
        domains=sorted({r["domain"] for r in rows})
        counts=np.array([[sum(rows[i]["domain"]==d for i in group) for d in domains] for group in groups])
        metrics={}
        rng=np.random.default_rng(431)
        draws=rng.integers(len(groups),size=(5000,len(groups))) if len(groups)>1 else None
        pairs=[("restored",c,c) for c in ("original","expanded","old_ce2","new_ce2","rrf")]
        pairs.append(("expanded","original","expanded_minus_original"))
        for policy,control,name in pairs:
            delta=np.array([ndcg_at_k(r["ranks"][policy],gold[r["domain"],r["qid"]],10)-
                            ndcg_at_k(r["ranks"][control],gold[r["domain"],r["qid"]],10) for r in rows])
            sums=np.array([[sum(delta[i] for i in group if rows[i]["domain"]==d) for d in domains] for group in groups])
            point=float(np.mean(sums.sum(0)/counts.sum(0)))
            interval=None
            valid=0
            if draws is not None:
                sizes=counts[draws].sum(1)
                allowed=(sizes>0).all(1)
                values=(sums[draws].sum(1)[allowed]/sizes[allowed]).mean(1)
                valid=len(values)
                if valid:
                    interval=np.quantile(values,[.025,.975]).tolist()
            metrics[name]=dict(point=point,ci95=interval,valid_draws=valid)
        results[cohort]=dict(n=len(rows),components=len(groups),
                            largest_component=max(map(len,groups)),component_sizes=sorted(map(len,groups),reverse=True),
                            contrasts=metrics)
        print(cohort,len(rows),len(groups),"largest",max(map(len,groups)),metrics["original"])
    save(out,dict(prediction_sha256=p["sha256"],cohorts=results,
                  method="Connected components of shared labeled support paragraphs; resample components and preserve equal-hop aggregation. Secondary sensitivity analysis."))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","predictions","output"):
        cli.add_argument("--"+k,type=Path,required=True)
    a=cli.parse_args()
    audit(a.root,a.predictions,a.output)
