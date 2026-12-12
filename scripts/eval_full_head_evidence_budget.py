"""Test how far a fixed evidence reader can improve the maintained top ten."""

import argparse
from collections import defaultdict
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import key, measurements, movements
from audit_grade_budget_reallocation import value
from audit_promotion_landing import external_labels
from check_head_release import label_bank
from conditional_residual_retrieval import file_sha, load, save
from eval_external_head_gate import SOURCE_LABELS
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


PANELS = {"reteco-183":183, "reteco-242":242, "musique":192, "multihop_news":42}
ARMS = ("tail_guard", "tail_mean", "wide_guard", "wide_mean", "open_one", "open_three", "consensus_60")
DISCOUNT = 1 / np.log2(np.arange(10) + 2)
TAIL_DIAGNOSTICS = (("tail_guard","base"), ("tail_mean","base"))
PAIRS = (("wide_guard","tail_guard"), ("wide_guard","wide_mean"), ("tail_guard","tail_mean"),
         ("open_one","base"), ("open_three","base"), ("open_three","open_one"), ("consensus_60","base"))


def exact_match(gain, k, require_gain=False):
    """Take exactly k disjoint real edges by reserving the other slots for dummies."""
    n,m = gain.shape
    if k == 0:
        return [], 0.
    if k > min(n,m):
        raise ValueError("Exchange count exceeds available pool")
    weights = np.zeros((n+m-k,n+m-k))
    if require_gain:
        penalty = -(k+1) * (1+np.max(np.abs(gain)))
        weights[:n,:m] = np.where(gain>0,gain,penalty)
    else:
        weights[:n,:m] = gain
    weights[n:,m:] = -np.inf
    i,j = linear_sum_assignment(weights, maximize=True)
    edges = [(a,b) for a,b in zip(i,j,strict=True) if a < n and b < m]
    if len(edges) != k:
        raise ValueError("Assignment violated match cardinality")
    if require_gain and any(gain[a,b] <= 0 for a,b in edges):
        return [], -np.inf
    return edges, sum(gain[a,b] for a,b in edges)


def up_to(gain, budget):
    pairs, score = [], 0.
    for k in range(1,budget+1):
        candidate, total = exact_match(gain,k,require_gain=True)
        if total > score:
            pairs, score = candidate, total
    return pairs


def exchange(base, outsiders, picks, offset=0):
    output = base.copy()
    for i,j in picks:
        output[i+offset] = outsiders[j]
    return output


def policy(row, base, grades, fused):
    if len(set(base)) != 10 or len(set(row["docs"])) != 60 or set(grades) != set(row["docs"]):
        raise ValueError("Expected frozen top ten and sixty assessed documents")
    outsiders = [d for d in row["docs"] if d not in base]
    views = {d:np.asarray((g["direct"],value(g,"verified"))) for d,g in grades.items()}
    diff = (np.stack([views[d] for d in outsiders])[None,:,:]
            - np.stack([views[d] for d in base])[:,None,:]) * DISCOUNT[:,None,None]
    robust, average = diff.min(axis=2), diff.mean(axis=2)
    tail = up_to(robust[-3:],3)
    k = len(tail)
    arms = {"tail_guard":exchange(base,outsiders,tail,7),
            "tail_mean":exchange(base,outsiders,exact_match(average[-3:],k)[0],7),
            "wide_guard":exchange(base,outsiders,exact_match(robust,k,require_gain=True)[0]),
            "wide_mean":exchange(base,outsiders,exact_match(average,k)[0]),
            "open_one":exchange(base,outsiders,up_to(robust,1)),
            "open_three":exchange(base,outsiders,up_to(robust,3)),
            "consensus_60":fused}
    edits = {a:sum(before!=after for before,after in zip(base,rank,strict=True)) for a,rank in arms.items()}
    if any(edits[a]!=k for a in ARMS[:4]) or any(
        len(set(r))!=10 or not set(r)<=set(row["docs"]) for r in arms.values()
    ):
        raise ValueError("Replay policy violates the fixed pool or matched edit count")
    return dict(domain=row["domain"], qid=row["qid"], docs=row["docs"], base=base, ranks=arms)


def reader_rows(args):
    original = load(args.source)
    lock = load(args.lock)
    scope = args.panel
    is_native = scope.startswith("reteco")
    if len(original["rows"]) != len(lock["rows"]) or len(original["rows"]) != PANELS[scope]:
        raise ValueError("Unexpected query cohort")
    if original["lock_sha256"] != file_sha(args.lock):
        raise ValueError("Published predictions differ from the locked reader inputs")
    if is_native:
        if original["direct_only"]:
            raise ValueError("Use the full three-stage completed native results")
        bank = {key(r):r["grades"] for r in original["rows"]}
        corpus_sha, label_sha = None, None
    else:
        if (original["dataset"] != scope or file_sha(args.measurement) != original["measurement_sha256"]):
            raise ValueError("Independent original scores differ from their published hash")
        bank, direct, _ = measurements(args.measurement,lock["rows"],60,split="external")
        if direct:
            raise ValueError("Use the matched full three-stage external scores")
        corpus_sha, label_sha = original["corpus_sha256"], lock["labels_sha256"]
    for r,s in zip(original["rows"],lock["rows"],strict=True):
        if key(r) != key(s) or r["docs"] != s["docs"] or (is_native and s.get("split")!="train"):
            raise ValueError("Reader candidates or question identities changed")
        base_name, fusion_name = ("archived","consensus_60") if is_native else ("read14","read60")
        yield r,s,r["rankings"][base_name],bank[key(r)],r["rankings"][fusion_name],corpus_sha,label_sha


def freeze(args):
    start = perf_counter()
    scope = args.panel
    rows = []
    for row,_,base,grades,fusion,corpus_sha,label_sha in reader_rows(args):
        rows.append(policy(row,base,grades,fusion))
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError("Repeated topic in frozen rankings")
    save(args.output,dict(panel=scope,rows=rows,rows_sha256=digest(rows),source_sha256=file_sha(args.source),
                          corpus_sha256=corpus_sha,labels_sha256=label_sha,freeze_wall_seconds=perf_counter()-start))
    print(scope,len(rows),"frozen",flush=True)


def upper_bounds(row,gold):
    base, docs = row["base"], row["docs"]
    denom = DISCOUNT[:min(10,len(gold))].sum() or 1.
    slots = [i for i,d in enumerate(base) if d not in gold]
    bounds = {}
    for width in (14,60):
        options = len((set(docs[:width])-set(base)) & gold)
        for cap in (1,3,10):
            for name,pos in (("tail",[i for i in slots if i>=7]),("all",slots)):
                bounds[f"{width}_{cap}_{name}"] = float(DISCOUNT[pos[:min(cap,options)]].sum()/denom)
    bounds["order_only"] = ndcg_at_k(sorted(set(base)&gold),gold)-ndcg_at_k(base,gold)
    return bounds


def evaluation_labels(packet,args):
    if digest(packet["rows"]) != packet["rows_sha256"]:
        raise ValueError("The frozen rankings changed")
    scope = packet["panel"]
    if scope.startswith("reteco"):
        groups = {r["domain"] for r in packet["rows"]}
        gold_by_domain = {d:load_qrels(args.data_root/d/"qrels_train.txt") for d in groups}
        labels = {key(r):gold_by_domain[r["domain"]][r["qid"]] for r in packet["rows"]}
    else:
        if file_sha(args.data_root/SOURCE_LABELS[scope])!=packet["labels_sha256"]:
            raise ValueError("Original independent relevance judgments changed")
        labels = label_bank(packet["rows"],None,args.data_root,scope)
        reference,_,_ = external_labels(args.archive,scope)
        if labels!=reference:
            raise ValueError("Independent gold labels failed replay")
    return labels


def score(args):
    started = perf_counter()
    packet = load(args.predictions)
    labels = evaluation_labels(packet,args)
    scope = packet["panel"]
    rows, clusters, by = [], [], defaultdict(list)
    slots = ("ranks_1_3","ranks_4_7","ranks_8_10")
    per_slot = {arm:{slot:dict(removed=0,added=0,edits=0) for slot in slots}
                for arm in ("wide_guard","tail_guard")}
    for r in packet["rows"]:
        d,q = key(r)
        gold = labels[d,q]
        orders = {"base":r["base"]} | r["ranks"]
        scores = {a:ndcg_at_k(rank,gold) for a,rank in orders.items()}
        changes = {a:movements(r["base"],order,gold) for a,order in r["ranks"].items()}
        for a,m in changes.items():
            m["edits"] = sum(x!=y for x,y in zip(r["base"],r["ranks"][a],strict=True))
            if abs(sum(m[x+"_ndcg"] for x in ("admission","departure","retained"))-(scores[a]-scores["base"]))>1e-12:
                raise ValueError("Membership movement and metric differ")
        for arm,groups in per_slot.items():
            for i,(before,after) in enumerate(zip(r["base"],orders[arm],strict=True)):
                if before != after:
                    outcome = groups[slots[0 if i<3 else 1 if i<7 else 2]]
                    outcome["edits"] += 1
                    outcome["removed"] += int(before in gold)
                    outcome["added"] += int(after in gold)
        support = ["doc:"+d for d in sorted(gold)]
        if scope.startswith("reteco"):
            support.append("family:"+q.rsplit("_",1)[0])
        clusters.append(dict(corpus_sha256=packet["corpus_sha256"] or d,positive_ids=support))
        by[d].append(len(rows))
        rows.append(dict(domain=d,qid=q,scores=scores,changes=changes,oracle=upper_bounds(r,gold),
                         complete={a:bool(gold) and gold<=set(order) for a,order in orders.items()}))
    groups = [np.asarray(v) for v in by.values()]
    names = [f"{a}_vs_{b}" for a,b in PAIRS]
    delta = np.asarray([[r["scores"][a]-r["scores"][b] for a,b in PAIRS] for r in rows])
    intervals = paired_intervals(clusters,groups,delta,list(by),names)
    tail_names = [f"{a}_vs_{b}" for a,b in TAIL_DIAGNOSTICS]
    tail_delta = np.asarray([[r["scores"][a]-r["scores"][b] for a,b in TAIL_DIAGNOSTICS] for r in rows])
    exploratory = paired_intervals(clusters,groups,tail_delta,list(by),tail_names)

    def macro(get):
        return mean(mean(get(rows[i]) for i in indices) for indices in groups)

    scores = {a:macro(lambda r:r["scores"][a]) for a in rows[0]["scores"]}
    cost = dict(freeze_seconds=packet["freeze_wall_seconds"],score_seconds=perf_counter()-started,
                model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)
    save(args.output,dict(panel=scope,rows=rows,scores=scores,intervals=intervals,cost=cost,
                          exploratory_tail_vs_base=exploratory,region_changes=per_slot,
                          oracle={k:macro(lambda r:r["oracle"][k]) for k in rows[0]["oracle"]},
                          complete={a:macro(lambda r:r["complete"][a]) for a in scores},
                          movement={a:{k:sum(r["changes"][a][k] for r in rows) for k in (
                              "entrants","departures","edits")} for a in ARMS},
                          prediction_sha256=file_sha(args.predictions)))
    print(scope,scores,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode",required=True)
    for mode,run,paths in (
        ("freeze",freeze,("source","lock")), ("score",score,("predictions","data-root","archive")),
    ):
        p = sub.add_parser(mode)
        for path in (*paths,"output"):
            p.add_argument("--"+path,type=Path,required=True)
        if mode == "freeze":
            p.add_argument("--panel",choices=PANELS,required=True)
            p.add_argument("--measurement",type=Path)
        p.set_defaults(run=run)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output file")
    if args.mode=="freeze" and not args.panel.startswith("reteco") and args.measurement is None:
        cli.error("External freezing needs its original measured grades")
    args.run(args)


if __name__ == "__main__":
    main()
