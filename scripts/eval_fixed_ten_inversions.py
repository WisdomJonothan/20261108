"""Test which grade-driven inversions improve a frozen ten-document ranking."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_grade_budget_reallocation import value
from conditional_residual_retrieval import file_sha, load, save
from eval_full_head_evidence_budget import DISCOUNT, PANELS, evaluation_labels, key, reader_rows
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


CAP = 3
SIZE = 10
PAIR_IDS = tuple(combinations(range(SIZE),2))
LEFT, RIGHT = np.asarray(PAIR_IDS).T
ARMS = ("guarded","matched_mean","matched_joint","matched_source","bounded_mean","full_grade")
CONTRASTS = (("guarded","matched_mean"),("guarded","base"),("guarded","matched_joint"),
             ("guarded","matched_source"),("bounded_mean","base"),("full_grade","base"))


def candidates():
    """Enumerate orders no more than three adjacent swaps from the original."""
    origin = tuple(range(SIZE))
    previous, seen = {origin}, {origin}
    orders = [origin]
    distance = [0]
    for k in range(1,CAP+1):
        level = set()
        for p in previous:
            for i in range(SIZE-1):
                q = p[:i] + (p[i+1],p[i]) + p[i+2:]
                if q not in seen:
                    level.add(q)
        seen.update(level)
        orders.extend(sorted(level))
        distance.extend([k]*len(level))
        previous = level
    p = np.asarray(orders)
    pos = np.argsort(p,axis=1)
    inversions = pos[:,LEFT]>pos[:,RIGHT]
    if not np.array_equal(inversions.sum(1),distance):
        raise ValueError("Adjacent-swap distance and inversion count differ")
    return p, inversions, np.asarray(distance)


def source_protection(base, first, second):
    def observed_prior(voter):
        observed = {doc:i for i,doc in enumerate(voter)}
        absent = len(voter)
        positions = np.asarray([observed.get(d,absent) for d in base])
        return (positions[LEFT]<positions[RIGHT]) & (positions[RIGHT]<absent)

    return observed_prior(first) & observed_prior(second)


def rank_one_query(base, grades, source, order_bank):
    candidates, inversions, distance = order_bank
    raw = np.asarray([[grades[d]["direct"],value(grades[d],"verified")] for d in base])
    pair_support = (raw[RIGHT]>raw[LEFT]).all(axis=1)
    prior = source_protection(base,source["upstream"],source["pointwise"])
    joint = ~(inversions & ~pair_support).any(axis=1)
    respected = ~(inversions & prior).any(axis=1)
    utility = raw.mean(axis=1)[candidates] @ DISCOUNT
    selected = int(np.argmax(np.where(joint & respected,utility,-np.inf)))
    moves = int(distance[selected])
    exact = distance == moves
    indices = dict(guarded=selected,
                   matched_mean=int(np.argmax(np.where(exact,utility,-np.inf))),
                   matched_joint=int(np.argmax(np.where(exact & joint,utility,-np.inf))),
                   matched_source=int(np.argmax(np.where(exact & respected,utility,-np.inf))),
                   bounded_mean=int(np.argmax(utility)))
    ranks = {a:[base[i] for i in candidates[j]] for a,j in indices.items()}
    ranks["full_grade"] = [base[i] for i in np.argsort(-raw.mean(axis=1),kind="stable")]
    pairs = dict(agree=int(pair_support.sum()), protected=int(prior.sum()),
                 eligible=int((pair_support & ~prior).sum()))
    return ranks,moves,pairs


def freeze(args):
    begin = perf_counter()
    order_bank = candidates()
    rows = []
    for row,source,base,grades,_,corpus_sha,label_sha in reader_rows(args):
        if len(set(base))!=SIZE or not set(base)<=set(grades):
            raise ValueError("The maintained membership needs one measured score per document")
        ranks,moves,pairs = rank_one_query(base,grades,source,order_bank)
        rows.append(dict(domain=row["domain"],qid=row["qid"],base=base,ranks=ranks,moves=moves,pairs=pairs))
    if len(rows)!=PANELS[args.panel] or len({key(r) for r in rows})!=len(rows):
        raise ValueError("Unexpected held-out roster")
    save(args.output,dict(panel=args.panel,rows=rows,rows_sha256=digest(rows),source_sha256=file_sha(args.source),
                          corpus_sha256=corpus_sha,labels_sha256=label_sha,freeze_seconds=perf_counter()-begin))
    print(args.panel,len(rows),"frozen",sum(r["moves"] for r in rows),"accepted inversions",flush=True)


def graded_pairs(base,order,gold):
    loc = {d:i for i,d in enumerate(order)}
    changes = [(a,b) for a,b in combinations(base,2) if loc[a]>loc[b]]
    return dict(flips=len(changes), helps=sum(a not in gold and b in gold for a,b in changes),
                harms=sum(a in gold and b not in gold for a,b in changes),
                top_corrected=int(base[0] not in gold and order[0] in gold),
                top_lost=int(base[0] in gold and order[0] not in gold))


def score(args):
    begin = perf_counter()
    packet = load(args.predictions)
    labels = evaluation_labels(packet,args)
    rows, groups, cluster = [], defaultdict(list), []
    orders,_,distance = candidates()
    for r in packet["rows"]:
        d,q = key(r)
        gold, base, ranks = labels[d,q], r["base"], r["ranks"]
        before = ndcg_at_k(base,gold)
        grades = np.asarray([doc in gold for doc in base])
        ideal = DISCOUNT[:min(SIZE,len(gold))].sum() or 1.0
        trial_gains = (grades[orders] @ DISCOUNT) / ideal - before
        comparisons = {a:graded_pairs(base,rank,gold) for a,rank in ranks.items()}
        if any(len(rank)!=SIZE or set(rank)!=set(base) for rank in ranks.values()) or any(
                comparisons[a]["flips"]!=r["moves"] for a in ARMS[:4]):
            raise ValueError("The ranking left the fixed membership or edit budget")
        observed = {a:ndcg_at_k(rank,gold) for a,rank in ranks.items()}
        groups[d].append(len(rows))
        support = ["doc:"+doc for doc in sorted(gold)]
        if packet["panel"].startswith("reteco"):
            support.append("family:"+q.rsplit("_",1)[0])
        cluster.append(dict(corpus_sha256=packet["corpus_sha256"] or d,positive_ids=support))
        rows.append(dict(domain=d,qid=q,scores={"base":before} | observed,flips=comparisons,
                         opportunity=dict(matched=float(max(trial_gains[distance<=r["moves"]])),
                                          cap=float(max(trial_gains)),unlimited=(
                                              ndcg_at_k(sorted(set(base)&gold),gold)-before))))
    by = [np.asarray(v) for v in groups.values()]
    names = [f"{a}_vs_{b}" for a,b in CONTRASTS]
    delta = np.asarray([[r["scores"][a]-r["scores"][b] for a,b in CONTRASTS] for r in rows])
    paired = paired_intervals(cluster,by,delta,list(groups),names)

    def macro(get):
        return mean(mean(get(rows[i]) for i in ids) for ids in by)

    scores = {a:macro(lambda r:r["scores"][a]) for a in ("base",*ARMS)}
    save(args.output,dict(panel=packet["panel"],rows=rows,scores=scores,intervals=paired,
                          opportunity={k:macro(lambda r:r["opportunity"][k]) for k in rows[0]["opportunity"]},
                          pair_counts={a:{k:sum(r["flips"][a][k] for r in rows)
                                         for k in rows[0]["flips"][a]} for a in ARMS},
                          prediction_sha256=file_sha(args.predictions),cost=dict(
                              freeze_seconds=packet["freeze_seconds"],score_seconds=perf_counter()-begin,
                              model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    print(packet["panel"],scores,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode",required=True)
    for mode,run,flags in (
        ("freeze",freeze,("source","lock")), ("score",score,("predictions","data-root","archive")),
    ):
        p = sub.add_parser(mode)
        for flag in (*flags,"output"):
            p.add_argument("--"+flag,type=Path,required=True)
        if mode == "freeze":
            p.add_argument("--panel",choices=PANELS,required=True)
            p.add_argument("--measurement",type=Path)
        p.set_defaults(run=run)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh result path")
    if args.mode=="freeze" and not args.panel.startswith("reteco") and args.measurement is None:
        cli.error("Independent source requires its physical score export")
    args.run(args)


if __name__ == "__main__":
    main()
