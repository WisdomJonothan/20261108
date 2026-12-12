"""Test the cost of removing an incumbent at a matched one-exchange budget."""

import argparse
from collections import Counter, defaultdict
from math import log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright, bright_labels, full_ranks, key, native
from eval_source_rank_fusion import RRF_K
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ("calibrated", "same_nominee_rrf", "same_nominee_tenth", "rrf")
TAIL = (7, 8, 9)
DISCOUNT = {i: 1 / log2(i + 2) for i in TAIL}


def features(row, measured, source_ranks):
    ranks = full_ranks(row, measured, source_ranks)
    base_set = set(row["ranks"]["slot_rrf"])
    base = [d for d in ranks["all_source_rrf"] if d in base_set]
    original = {d:i for i,d in enumerate(row["original"], 1)}
    docs = ranks["ce"]
    retrieval = [min(original.get(d,201), source_ranks.get(d,201)) for d in docs]
    if len(docs) != 100 or max(retrieval) > 200:
        raise ValueError("Candidate scores need 100 actual retrieval positions")
    return dict(domain=row["domain"], qid=str(row["qid"]), base=base, docs=docs,
                retrieval=retrieval, novel=[d for d in docs if d not in original and d not in base_set])


def labels(rows, data_root):
    return {d:load_qrels(data_root/d/"qrels_train.txt") for d in {r["domain"] for r in rows}}


def fit(rows, judgments):
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    counts = Counter(r["domain"] for r in rows)
    x = np.concatenate([design(r) for r in rows])
    y = [doc in judgments[r["domain"]][r["qid"]] for r in rows for doc in r["docs"]]
    weights = np.repeat([1/counts[r["domain"]] for r in rows], 100)
    with threadpool_limits(2):
        model = LogisticRegression(C=1, max_iter=1000)
        model.fit(x, y, sample_weight=weights / weights.mean())
    return model, sum(y)


def design(row):
    return np.log(np.column_stack((101 / np.arange(1,101), 201 / np.asarray(row["retrieval"]))))


def choose(row, probabilities):
    p = dict(zip(row["docs"], probabilities, strict=True))
    votes = {d:1/(RRF_K+i) + 1/(RRF_K+j) for i,(d,j) in enumerate(
        zip(row["docs"], row["retrieval"], strict=True), 1)}
    novel, base = row["novel"], row["base"]

    def nominee(values):
        return min(novel, key=lambda d:(-values[d],d))

    def target(values, doc):
        return max(TAIL, key=lambda i:((values[doc]-values[base[i]])*DISCOUNT[i], i))

    edits = dict.fromkeys(ARMS)
    if novel:
        doc = nominee(p)
        slot = target(p, doc)
        if p[doc] > p[base[slot]]:
            other = nominee(votes)
            edits = dict(calibrated=(slot,doc), same_nominee_rrf=(target(votes,doc),doc),
                         same_nominee_tenth=(TAIL[-1],doc), rrf=(target(votes,other),other))
    return {k:v for k,v in row.items() if k not in ("docs","retrieval")} | {"edits":edits}


def freeze(args):
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    trained = native(args, load(args.discovery), features)
    held = native(args, load(args.heldout), features)
    if len(trained) != 183 or len(held) != 1022 or (
        {key(r) for r in trained} & {key(r) for r in held}
        or {r["component"] for r in trained} & {r["component"] for r in held}
    ):
        raise ValueError("Training and evaluation must have disjoint query and support components")
    model, positive = fit(trained, labels(trained, args.data_root))
    fit_wall_seconds = perf_counter()-start
    tied = {"discovery":file_sha(args.discovery), "heldout":file_sha(args.heldout), "bright":file_sha(args.bright_source)}
    for name, candidates in (("reteco", held), ("bright", bright(
        argparse.Namespace(work=args.bright_work), load(args.bright_source), features
    ))):
        begin = perf_counter()
        with threadpool_limits(2):
            x = np.concatenate([design(r) for r in candidates])
            ps = model.predict_proba(x)[:,1].reshape(-1,100)
        rows = [choose(r,p) for r,p in zip(candidates,ps,strict=True)]
        if len(rows) != len({key(r) for r in rows}):
            raise ValueError("Duplicate fitted-policy question")
        save(args.output/f"{name}_displacement_predictions_20261212.json.gz",
             dict(dataset=name, rows=rows, rows_sha256=digest(rows), lineage=tied,
                  fit=dict(n=len(trained), positives=positive, intercept=model.intercept_.tolist(),
                           coefficients=model.coef_.tolist(), seconds_including_loader=fit_wall_seconds),
                  prediction_seconds=perf_counter()-begin))
        print(name, "frozen", len(rows), "edited",sum(r["edits"]["calibrated"] is not None for r in rows), flush=True)


def evaluate_row(row, gold):
    base, edits = row["base"], row["edits"]
    before = ndcg_at_k(base,gold)
    edited = [e for e in edits.values() if e is not None]
    if edited and (len(edited) != len(ARMS) or len({edits[a][1] for a in ARMS[:3]}) != 1):
        raise ValueError("The number of edits and the first three entrants must match")
    changes, scores = {}, {}
    for arm,e in edits.items():
        ranked = base.copy()
        admitted = removed = False
        if e is not None:
            slot, doc = e
            if slot not in TAIL or doc not in row["novel"] or doc in base:
                raise ValueError("An exchange must take a novel candidate and use an eligible slot")
            admitted, removed = doc in gold, ranked[slot] in gold
            ranked[slot] = doc
        changes[arm] = [int(admitted),int(removed)]
        scores[arm] = ndcg_at_k(ranked,gold)
    ideal = sum(1/log2(i+2) for i in range(min(len(gold),10))) or 1.
    best_slot = max((DISCOUNT[i] for i in TAIL if base[i] not in gold), default=0.) / ideal
    oracle = best_slot * bool(gold.intersection(row["novel"]))
    return dict(base=before, scores=scores, changes=changes, edited=bool(edited),
                oracle=dict(all_queries=oracle, edited_queries=oracle*bool(edited),
                            fixed_nominee=best_slot*bool(edited and edited[0][1] in gold)))


def summarize(rows, is_native):
    by = defaultdict(list)
    for i,r in enumerate(rows):
        by[r["domain"]].append(i)
    groups = [np.asarray(v) for v in by.values()]
    controls = ("base", *ARMS[1:])
    delta = [[r["scores"]["calibrated"]-(r["base"] if a=="base" else r["scores"][a])
              for a in controls] for r in rows]
    intervals = paired_intervals(rows, groups, np.asarray(delta), list(by), list(controls),
                                 [r["component"] for r in rows] if is_native else None)

    def macro(get):
        return mean(mean(get(rows[i]) for i in indices) for indices in groups)

    counts = {}
    for a in ARMS:
        observed = [r["changes"][a] for r in rows if r["edited"]]
        counts[a] = dict(admitted=sum(x for x,y in observed), removed=sum(y for x,y in observed),
                         improved=sum(x>y for x,y in observed), hurt=sum(x<y for x,y in observed))
    return dict(n=len(rows), edits=sum(r["edited"] for r in rows), baseline=macro(lambda r:r["base"]),
                scores={a:macro(lambda r:r["scores"][a]) for a in ARMS}, counts=counts,
                oracle={name:macro(lambda r:r["oracle"][name]) for name in (
                    "all_queries","edited_queries","fixed_nominee")}, intervals=intervals)


def score(args):
    start = perf_counter()
    frozen = load(args.predictions)
    if digest(frozen["rows"]) != frozen["rows_sha256"]:
        raise ValueError("Frozen exchange predictions changed")
    is_native = frozen["dataset"] == "reteco"
    if is_native:
        gold, excluded, overlap = labels(frozen["rows"], args.data_root), {}, set()
    else:
        domains = {r["domain"] for r in frozen["rows"]}
        gold, excluded, overlap = bright_labels(args.data_root, args.archive, domains)
    rows = []
    for r in frozen["rows"]:
        d,q = key(r)
        if not is_native and excluded[d][q].intersection(r["base"] + r["novel"]):
            raise ValueError("A document in the BRIGHT pool is excluded")
        positive = gold[d][q]
        cluster = {"component":r["component"]} if is_native else {
            "corpus_sha256":r["corpus_sha256"],"positive_ids":sorted(positive)}
        rows.append(dict(domain=d,qid=q,overlap=(d,q) in overlap) | cluster | evaluate_row(r,positive))
    full = summarize(rows,is_native)
    clean = None if is_native else summarize([r for r in rows if not r["overlap"]],False)
    if clean is not None and clean["n"] != 1377:
        raise ValueError("The independent BRIGHT overlap roster changed")
    save(args.output, dict(dataset=frozen["dataset"], full=full, overlap_removed=clean,
                          rows=[{k:v for k,v in r.items() if k!="positive_ids"} for r in rows],
                          prediction_sha256=file_sha(args.predictions),
                          cost=dict(fit=frozen["fit"], prediction_seconds=frozen["prediction_seconds"],
                                    score_seconds=perf_counter()-start, new_ce_calls=0, prompt_tokens=0,
                                    gpu_seconds=0, paid_api_calls=0)))
    print(frozen["dataset"],full["scores"],full["counts"],full["oracle"],flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    for mode, fn, flags in (
        ("freeze", freeze, ("discovery","heldout","work","data-root","bright-source","bright-work")),
        ("score", score, ("predictions","data-root","archive")),
    ):
        p = sub.add_parser(mode)
        for f in (*flags,"output"):
            p.add_argument("--"+f,type=Path,required=True)
        p.set_defaults(run=fn)
    args = cli.parse_args()
    if args.mode == "freeze":
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output/f"{d}_displacement_predictions_20261212.json.gz").exists() for d in ("reteco","bright")):
            cli.error("Use a fresh prediction output directory")
    elif args.output.exists():
        cli.error("Use a fresh score output")
    args.run(args)


if __name__ == "__main__":
    main()
