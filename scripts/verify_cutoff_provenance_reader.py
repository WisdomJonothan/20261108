"""Independently reproduce the cutoff reader's metrics and verify its recovered ledgers."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from pytrec_eval import RelevanceEvaluator

from conditional_residual_retrieval import file_sha, load
from cross_source_rank_roles import bright_labels, key
from eval_novel_displacement import labels
from score_query_fusion_ce import digest


def check_scores(args, name, predictions, result):
    rows = predictions["rows"]
    by_domain = defaultdict(list)
    for r in rows:
        by_domain[r["domain"]].append(r)
    if name=="reteco":
        gold=labels(rows,args.native_data)
        exclusions={}
    else:
        gold,exclusions,_=bright_labels(args.bright_work,args.archive,by_domain)
    observed={key(r):r for r in result["rows"]}
    if len(observed)!=len(rows):
        raise ValueError("A scored query was lost or duplicated")
    verified=0
    for d,group in by_domain.items():
        arms=["base",*group[0]["edits"]]
        rel={str(r["qid"]):dict.fromkeys(gold[d][str(r["qid"])],1) for r in group}
        evaluator=RelevanceEvaluator(rel,{"ndcg_cut.10"})
        for arm in arms:
            run={}
            used=0
            for r in group:
                key_q=str(r["qid"])
                head=r["base"].copy()
                doc=r["edits"].get(arm)
                if doc is not None:
                    head[9]=doc
                    used+=1
                if len(set(head))!=10 or (exclusions and exclusions[d][key_q].intersection(head)):
                    raise ValueError("Invalid top ten")
                run[key_q]={x:10-i for i,x in enumerate(head)}
            if arm!="base" and used!=result["full"]["quotas"][d]:
                raise ValueError("Edit budget changed")
            values=evaluator.evaluate(run)
            if set(values)!=set(run):
                raise ValueError("The reference scorer omitted a query")
            for q,item in values.items():
                reference=observed[d,q]
                expected=reference["base"]+reference["outcomes"].get(arm,{}).get("gain",0.)
                if abs(item["ndcg_cut_10"]-expected)>1e-12:
                    raise ValueError(f"Official-compatible scorer disagrees on {name} {d} {q} {arm}")
                verified+=1
    return verified


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","native-data","bright-work","lock","measured","predictions","result","native","padding"):
        ap.add_argument("--"+n,required=True,type=Path)
    a=ap.parse_args()
    lock,m,p,r,native,pad=(load(getattr(a,k)) for k in ("lock","measured","predictions","result","native","padding"))
    if (m["identity"]["lock"]!=file_sha(a.lock) or p["measurement_sha256"]!=file_sha(a.measured)
        or r["source_sha256"]!=file_sha(a.predictions) or pad["lock_sha256"]!=file_sha(a.lock)
        or digest(m["rows"])!=m["rows_sha256"]):
        raise ValueError("Measurement and prediction lineage mismatch")
    cohort={(name,*key(row)):row["documents"] for name,rows in lock["datasets"].items() for row in rows}
    scores={(row["dataset"],*key(row)):row for row in m["rows"]}
    if len(scores)!=len(m["rows"]) or set(scores)!=set(cohort):
        raise ValueError("A frozen scoring row is missing or repeated")
    for k,docs in cohort.items():
        if set(docs)!=set(scores[k]["logits"]) or set(docs)!=set(scores[k]["tokens"]):
            raise ValueError("A frozen document did not receive a logit and token count")
    calls=Counter()
    tokens=Counter()
    for (name,domain,_),row in scores.items():
        group=f"{name}-{domain}"
        calls[group]+=len(row["logits"])
        tokens[group]+=sum(row["tokens"].values())
    for report in m["costs"]:
        g=report["group"]
        if (report["calls"],report["tokens"])!=(calls[g],tokens[g]) or (
            calls[g],tokens[g]
        )!=(pad["groups"][g]["inputs"],pad["groups"][g]["contiguous"]["input_tokens"]):
            raise ValueError(f"Physical measurement or input tokens drifted for {g}")
    if len(m["costs"])!=len(calls) or {c["group"] for c in m["costs"]}!=set(calls):
        raise ValueError("The physical ledger is missing a domain or counts one twice")
    for name,panel in p["datasets"].items():
        if digest(panel["rows"])!=panel["rows_sha256"]:
            raise ValueError("Frozen prediction records changed")
        result=r["results"][name]
        count=check_scores(a,name,panel,result)
        print(f"{name}: {count} per-query nDCG values, exact document roster and edit budgets",flush=True)
    actual=r["results"]["reteco"]
    old=native["results"]["reteco"]
    if actual["full"]!=old["full"] or actual["rows"]!=old["rows"]:
        raise ValueError("The merged experiment changed independently frozen native decisions")
    print(sum(calls.values()),"physical calls;",sum(tokens.values()),"prompt tokens; native results reproduced exactly")


if __name__=="__main__":
    main()
