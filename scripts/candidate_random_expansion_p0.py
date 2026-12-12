"""P1: is candidate-width degradation caused by count, depth, or high-score distractors?

Fix the original dense top-30 pool for every query.  Add the same number of
documents in two ways: the contiguous next documents, or a uniform random
sample of the original ranks 31-100.  A third diagnostic adds the highest-BGE
unjudged documents from that deep range.  The first comparison holds the number
of added documents and the BGE cost fixed while changing their depth/quality;
the third isolates the extreme-score tail.  Relevance labels are never used to
construct a ranking, only to report outcomes and to select the diagnostic
unjudged arm.
"""

import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import eval_candidate_width_p0 as p0


def domain_macro(rows, values, domains):
    by = defaultdict(list)
    for r, v in zip(rows, values):
        by[r["domain"]].append(float(v))
    return float(np.mean([np.mean(by[d]) for d in domains]))


def ranked_top(row, indices, method):
    indices = sorted(indices)
    dense = row["dense"][indices]
    tuned = row["tuned"][indices]
    if method == "fusion":
        ranking = p0.rank_fusion(dense, tuned)
    elif method == "bge":
        ranking = p0.rank_ce(tuned)
    elif method == "dense":
        ranking = p0.rank_dense(dense)
    else:
        raise ValueError(method)
    return [row["docs"][indices[i]] for i in ranking[:10]]


def evaluate(row, indices, method, base_top, base_ndcg, gold):
    top = ranked_top(row, indices, method)
    change = p0.mov(base_top, top, gold)
    added = [i for i in sorted(indices) if i >= 30]
    return dict(
        ndcg=p0.ndcg(top, gold),
        delta=p0.ndcg(top, gold) - base_ndcg,
        admission=change["admission_ndcg"],
        departure=change["departure_ndcg"],
        retained=change["retained_ndcg"],
        entrants=change["entrants"],
        departures=change["departures"],
        added_relevant=sum(row["docs"][i] in gold for i in added),
        added_docs=len(added),
    )


def build_rows(args):
    ns = SimpleNamespace(archive=args.archive, crossfit=args.crossfit, data=args.data,
                         baseline=args.baseline, strict_artifacts=True)
    banks = p0.build(ns)
    gold, steps = {}, {}
    for d in p0.DOMAINS:
        gold[d] = p0.load_qrels(args.data / d / "qrels_train.txt")
        steps[d] = p0.read_steps(args.data / d / "qrels_steps_train.txt")
    rows = []
    for key in sorted(banks, key=lambda x: (p0.DOMAINS.index(x[0]), x[1])):
        bank = banks[key]
        if bank["qid"] not in gold[bank["domain"]]:
            raise ValueError(f"missing qrels {key}")
        rows.append(dict(bank, gold=set(gold[bank["domain"]][bank["qid"]]),
                         steps=steps[bank["domain"]].get(bank["qid"], {})))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=Path("results/analysis"))
    ap.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--baseline", type=Path, default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--methods", default="fusion,bge")
    args = ap.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")
    methods = args.methods.split(",")
    if not methods or any(m not in ("fusion", "bge", "dense") for m in methods):
        raise SystemExit(f"bad methods: {methods}")
    rows = build_rows(args)
    print(f"[p1] {len(rows)} queries, repeats={args.repeats}, methods={methods}", flush=True)

    from analyze_bright_boundary_transfer import paired_intervals
    components = [r["component"] for r in rows]
    groups = [np.array([i for i, r in enumerate(rows) if r["domain"] == d]) for d in p0.DOMAINS]

    records = []
    for qi, row in enumerate(rows):
        base_top = {m: ranked_top(row, range(30), m) for m in methods}
        base_ndcg = {m: p0.ndcg(base_top[m], row["gold"]) for m in methods}
        deep = list(range(30, 100))
        unjudged = [i for i in deep if row["docs"][i] not in row["gold"]]
        qrec = dict(domain=row["domain"], qid=row["qid"], fold=row["fold"],
                    component=row["component"], base={m: base_ndcg[m] for m in methods},
                    additions={})
        for add in (10, 20, 40, 70):
            contiguous = list(range(30 + add))
            cell = dict(contiguous={}, random={}, top_unjudged={})
            for m in methods:
                cell["contiguous"][m] = evaluate(row, contiguous, m, base_top[m], base_ndcg[m], row["gold"])

            # One random stream per query and add-count; all methods share the subsets.
            rng = np.random.default_rng(
                20261213 + zlib.crc32(f"{row['domain']}/{row['qid']}".encode()) + add * 100003)
            sampled = {m: [] for m in methods}
            for _ in range(args.repeats):
                indices = list(range(30)) + list(rng.choice(deep, size=add, replace=False))
                for m in methods:
                    sampled[m].append(evaluate(row, indices, m, base_top[m], base_ndcg[m], row["gold"]))
            for m in methods:
                vals = sampled[m]
                cell["random"][m] = dict(
                    ndcg=float(np.mean([v["ndcg"] for v in vals])),
                    ndcg_sd=float(np.std([v["ndcg"] for v in vals])),
                    delta=float(np.mean([v["ndcg"] for v in vals])) - base_ndcg[m],
                    admission=float(np.mean([v["admission"] for v in vals])),
                    departure=float(np.mean([v["departure"] for v in vals])),
                    retained=float(np.mean([v["retained"] for v in vals])),
                    entrants=float(np.mean([v["entrants"] for v in vals])),
                    departures=float(np.mean([v["departures"] for v in vals])),
                    added_relevant=float(np.mean([v["added_relevant"] for v in vals])),
                    added_docs=add,
                )

            # Diagnostic only: highest tuned-score unjudged documents in ranks 31-100.
            chosen = sorted(unjudged, key=lambda i: (-row["tuned"][i], i))[:add]
            for m in methods:
                cell["top_unjudged"][m] = evaluate(
                    row, list(range(30)) + chosen, m, base_top[m], base_ndcg[m], row["gold"])
            qrec["additions"][str(add)] = cell
        records.append(qrec)
        if (qi + 1) % 200 == 0:
            print(f"[p1] {qi+1}/{len(rows)}", flush=True)

    summary = {}
    for add in (10, 20, 40, 70):
        cell = dict(contiguous={}, random={}, top_unjudged={}, paired={})
        base_macro = {m: domain_macro(records, [r["base"][m] for r in records], p0.DOMAINS)
                      for m in methods}
        for m in methods:
            for arm in ("contiguous", "random", "top_unjudged"):
                vals = [r["additions"][str(add)][arm][m]["ndcg"] for r in records]
                macro = domain_macro(records, vals, p0.DOMAINS)
                cell[arm][m] = dict(
                    ndcg=macro,
                    delta=macro - base_macro[m],
                    added_relevant=float(np.mean(
                        [r["additions"][str(add)][arm][m]["added_relevant"] for r in records])),
                    added_docs=float(np.mean(
                        [r["additions"][str(add)][arm][m]["added_docs"] for r in records])),
                )
            for arm in ("random", "top_unjudged"):
                diffs = np.array([[r["additions"][str(add)][arm][m]["ndcg"]
                                   - r["additions"][str(add)]["contiguous"][m]["ndcg"]]
                                  for r in records])
                cell["paired"][f"{arm}_minus_contiguous_{m}"] = paired_intervals(
                    records, groups, diffs, p0.DOMAINS, ["delta"], components)
        summary[str(add)] = cell

    payload = dict(meta=dict(questions=len(rows), repeats=args.repeats, methods=methods,
                             arms=["contiguous", "random", "top_unjudged"],
                             seed="20261213 + crc32(domain/qid) + add*100003",
                             caveat=("top_unjudged uses gold labels to exclude known positives, so it is "
                                     "diagnostic, not deployable. Random eligible pool is ranks 31-100; "
                                     "at add=70 it is exactly the full 100-document pool.")),
                   summary=summary, rows=records)
    p0.save(args.output, payload)
    print(json.dumps(dict(output=str(args.output),
                          random_minus_contiguous={k: {m: round(v["random"][m]["ndcg"]
                                                                 - v["contiguous"][m]["ndcg"], 6)
                                                        for m in methods} for k, v in summary.items()}),
                     indent=2))


if __name__ == "__main__":
    main()
