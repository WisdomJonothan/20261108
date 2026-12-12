"""Measure where judged support disappears between a deep shortlist and the top ten."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed, rank
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


def read_folds(prepared, baseline, work, costs):
    for fold, questions in prepared["panels"].items():
        file = work/f"fold{fold}-scores.json.gz"
        measured = load(file)
        identity = baseline["folds"][fold]
        if (file_sha(file) != costs[fold]["measurement_sha256"]
                or digest(measured["rows"]) != measured["row_sha256"]
                or measured["recipe"] != identity["recipe"]
                or measured["crossfit_snapshot"] != identity["snapshot"]
                or measured["input_sha256"] != prepared["input_hashes"][fold]["input_sha256"]):
            raise ValueError("A fold measurement or score recipe changed")
        for question, scores in zip(questions, measured["rows"], strict=True):
            if key(question) != key(scores) or question["document_ids"] != scores["docs"]:
                raise ValueError("A challenger no longer matches its score slot")
            yield question, {doc: p["score"] for doc,p in zip(scores["docs"],scores["documents"],strict=True)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared","baseline","predictions","results","work","data","output"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start = perf_counter()
    p,b,f,r = (load(v) for v in (args.prepared,args.baseline,args.predictions,args.results))
    if (digest(p["panels"]) != p["sha256"] or f["prepared_sha256"] != file_sha(args.prepared)
            or digest(f["rows"]) != f["sha256"] or f["baseline_sha256"] != file_sha(args.baseline)
            or r["predictions_sha256"] != file_sha(args.predictions)):
        raise ValueError("Use the completed and graded experiment")
    labels = {}
    for domain,checksum in b["judges"].items():
        path = args.data/domain/"qrels_train.txt"
        if file_sha(path) != checksum:
            raise ValueError("The original TRAIN labels changed")
        labels[domain] = load_qrels(path)
    bases, predictions = indexed(b["rows"]), indexed(f["rows"])
    counts = Counter(r["domain"] for r in b["rows"])
    rows = []
    for question,ragged in read_folds(p,b,args.work,f["physical_cost"]):
        d,q = key(question)
        original = bases[d,q]
        decided = predictions[d,q]
        gold = labels[d][q]
        logits = original["logits"] | ragged
        dense = original["dense"] | question["dense"]
        *head, incumbent = original["docs"]
        reference = original["ranks"]["raw30_fusion"]
        before = ndcg_at_k(reference,gold)

        def admitted(doc, same_slot=False, best_grade=False, use_dense=True):
            values = dense | {doc:dense[incumbent]} if same_slot else dense
            grades = logits
            if best_grade:
                grades = logits | {doc:max(logits[doc],max(logits[d] for d in head))}
            return rank([*head,doc],grades,values,use_dense)[:10]

        per_arm = {}
        for arm,pool in question["shortlists"].items():
            winner = max(pool,key=logits.__getitem__)
            final = admitted(winner,False)
            if decided["ranks"][arm+"_fusion"] != final or decided["nominees"][arm] != winner:
                raise ValueError("The published ranking did not match the observed BGE choices")
            positives = [doc for doc in pool if doc in gold]
            possible = [admitted(doc,False) for doc in positives]
            slot_variant = [admitted(doc,True) for doc in positives]
            grade_variant = [admitted(doc,best_grade=True) for doc in positives]
            both = [admitted(doc,same_slot=True,best_grade=True) for doc in positives]
            ce_only = [admitted(doc,use_dense=False) for doc in positives]
            def accessible(scenarios):
                return any(doc in seq for doc,seq in zip(positives,scenarios,strict=True))

            per_arm[arm] = dict(
                candidates_with_positive=bool(positives),
                positive_above_incumbent=any(logits[doc]>logits[incumbent] for doc in positives),
                positive_nominated=winner in gold,
                positive_delivered=winner in gold and winner in final,
                positive_returnable=accessible(possible),
                positive_returnable_at_slot_score=accessible(slot_variant),
                positive_returnable_at_best_ce_grade=accessible(grade_variant),
                positive_returnable_at_both_anchor_scores=accessible(both),
                positive_returnable_with_ce_only=accessible(ce_only),
                actual_logit_oracle_gain=max([0.]+[ndcg_at_k(seq,gold)-before for seq in possible]),
                slot_score_oracle_gain=max([0.]+[ndcg_at_k(seq,gold)-before for seq in slot_variant]))
        rows.append(dict(domain=d,qid=q,arms=per_arm))
    if len(rows) != 126:
        raise ValueError("Expected to audit the 126 original chosen topics")
    summary = {}
    for arm, metrics in rows[0]["arms"].items():
        domain_totals = defaultdict(Counter)
        for r in rows:
            domain_totals[r["domain"]].update(r["arms"][arm])
        summary[arm] = {m:(mean(domain_totals[d][m]/size for d,size in counts.items())
                           if m.endswith("_gain") else sum(g[m] for g in domain_totals.values()))
                        for m in metrics}
    save(args.output,dict(rows=rows,summary=summary,predictions_sha256=file_sha(args.predictions),
                          observed_scores_only=True,wall_seconds=perf_counter()-start))
    print(summary,flush=True)


if __name__ == "__main__":
    main()
