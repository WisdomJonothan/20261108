"""Localize missed deep-slot opportunities to topic allocation and nomination."""
import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_exchange import HEAD, fold_quotas
from eval_train_deep_candidate_compression import ideal
from official.scorer import load_qrels
from score_query_fusion_ce import digest


def summarize(group, budget, policy):
    edit = [r for r in group if r["edits"][policy]]
    if len(edit)!=budget:
        raise ValueError("The original fold allocation changed")
    actual = sum(r["actual"][policy] for r in group)
    fixed_questions = sum(r["all_candidate_gain"] for r in edit)
    fixed_candidate = sum(sorted((r["fixed_candidate"][policy] for r in group),reverse=True)[:budget])
    full = sum(sorted((r["all_candidate_gain"] for r in group),reverse=True)[:budget])
    if not (actual <= min(fixed_questions,fixed_candidate)+1e-12 and max(fixed_questions,fixed_candidate)<=full+1e-12):
        raise ValueError("An oracle excludes a valid choice or is inconsistent")
    return dict(actual=actual, fixed_questions=fixed_questions, fixed_nominees=fixed_candidate,
                both_open=full, useful_selected_queries=sum(r["all_candidate_gain"]>0 for r in edit),
                useful_nominee_queries=sum(r["fixed_candidate"][policy]>0 for r in group),
                useful_any_queries=sum(r["all_candidate_gain"]>0 for r in group))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("data","predictions","results","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start=perf_counter()
    p,s=load(args.predictions),load(args.results)
    if p["sha256"]!=digest(p["rows"]) or s["predictions_sha256"]!=file_sha(args.predictions):
        raise ValueError("Frozen cutoffs or judgments changed")
    by=defaultdict(lambda:defaultdict(list))
    for r in p["rows"]:
        by[r["domain"]][r["fold"]].append(r)
    observed={key(r):r for r in s["rows"]}
    policies=tuple(p["rows"][0]["proposals"])
    domains = {}
    for domain,folds in by.items():
        path=args.data/domain/"qrels_train.txt"
        if file_sha(path)!=p["judges"][domain]:
            raise ValueError("Judgment hash changed")
        gold=load_qrels(path)
        counts={fold:len(rows) for fold,rows in folds.items()}
        budgets=fold_quotas(counts)
        estimates=defaultdict(list)
        for f,rows in folds.items():
            reconstructed=[]
            for row in rows:
                original=observed[key(row)]
                relevant=gold[row["qid"]]
                protected=sum(doc in relevant for doc in row["docs"][:HEAD])
                incumbent=row["docs"][HEAD] in relevant
                old=ideal(protected+incumbent,len(relevant))
                gains={}
                for arm,(candidate,_) in row["proposals"].items():
                    if candidate not in row["docs"][HEAD+1:]:
                        raise ValueError("A nominated candidate was not in the original deep range")
                    gains[arm]=ideal(protected+(candidate in relevant),len(relevant))-old
                reconstructed.append(dict(edits=row["edits"],all_candidate_gain=original["oracle"],
                                          fixed_candidate=gains,
                                          actual={a:original["values"][a]["delta"] for a in policies}))
            for policy in policies:
                estimates[policy].append(summarize(reconstructed,budgets[f],policy))
        size=sum(counts.values())
        domains[domain]={a:{k:sum(r[k] for r in v)/(1 if k.startswith("useful") else size)
                            for k in v[0]} for a,v in estimates.items()}
    macro={a:{k:(sum if k.startswith("useful") else mean)(d[a][k] for d in domains.values())
              for k in next(iter(domains.values()))[a]} for a in policies}
    for a,d in macro.items():
        if not isclose(d["both_open"],s["oracle_gain"],abs_tol=1e-12) or not isclose(
            d["actual"],s["stats"][a]["delta"],abs_tol=1e-12
        ):
            raise ValueError("The diagnostic changed the original measurement")
    save(args.output,dict(macro=macro,domains=domains,seconds=perf_counter()-start,
                          prediction_sha256=file_sha(args.predictions),result_sha256=file_sha(args.results)))
    print(macro,flush=True)


if __name__=="__main__":
    main()
