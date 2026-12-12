"""Complete P0 candidate-width analysis on the frozen RETECO TRAIN banks.

All rankings are replayed from the released out-of-fold dense and BGE scores.
No model inference and no relevance labels are used to construct a ranking.

Arms
----
dense                 raw mxbai order
bge_zero              original BGE cross-encoder
bge_tuned             RETECO-tuned BGE cross-encoder
fusion_zero           equal-z dense + original BGE
fusion_tuned          equal-z dense + tuned BGE
rrf                   reciprocal-rank fusion of dense and tuned BGE
fixed_weight_cv       equal-z with a global weight selected on the other folds
fixed_ref30           both sources standardized on the first 30 documents
fixed_ref50           both sources standardized on the first 50 documents
fixed_ref75           both sources standardized on the first 75 documents
fixed_ref100          both sources standardized on the first 100 documents
fixed_d100_bK         dense stats from 100 docs, BGE stats from the K pool
fixed_b100_dK         BGE stats from 100 docs, dense stats from the K pool
oracle                ideal ordering of the labelled documents inside the K pool
"""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

DOMAINS = ("bitcoin", "cardano", "economics", "genealogy", "history", "hsm", "iota",
           "law", "monero", "politics", "quant", "travel", "workplace")
WIDTHS = (10, 15, 20, 30, 40, 50, 60, 75, 90, 100)
WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]
RRF_K = 60.0
SOURCE_SHA = None


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def plain(value):
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(plain(value), f, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def key(row):
    return str(row["domain"]), str(row["qid"])


def load_qrels(path):
    gold = defaultdict(set)
    with path.open(encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and int(p[3]) > 0:
                gold[p[0]].add(p[2])
    return gold


def read_steps(path):
    steps = defaultdict(lambda: defaultdict(set))
    with path.open(encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) < 4 or int(p[3]) <= 0 or "_step" not in p[0]:
                continue
            base, step = p[0].rsplit("_step", 1)
            steps[base][step].add(p[2])
    return steps


def ndcg(ranking, gold):
    grades = [1.0 if d in gold else 0.0 for d in ranking[:10]]
    ideal = WEIGHTS[:min(len(gold), 10)]
    den = sum(ideal)
    return sum(g * w for g, w in zip(grades, WEIGHTS)) / den if den else 0.0


def ideal(count, size):
    return sum(WEIGHTS[:min(count, 10)]) / sum(WEIGHTS[:min(size, 10)]) if size else 0.0


def z(values, reference=None):
    values = np.asarray(values, dtype=np.float64)
    reference = values if reference is None else np.asarray(reference, dtype=np.float64)
    spread = reference.std()
    if spread <= 1e-12:
        return np.zeros(len(values))
    return (values - reference.mean()) / spread


def order(scores):
    return np.argsort(-np.asarray(scores), kind="stable")


def rank_dense(dense):
    return order(dense)


def rank_ce(ce):
    return order(ce)


def rank_fusion(dense, ce):
    return order(z(dense) + z(ce))


def rank_fixed_reference(dense, ce, ref, pool=None):
    pool = len(dense) if pool is None else pool
    return order(z(dense[:pool], dense[:ref]) + z(ce[:pool], ce[:ref]))


def rank_asym_reference(dense, ce, pool, dense_ref, ce_ref):
    return order(z(dense[:pool], dense[:dense_ref]) + z(ce[:pool], ce[:ce_ref]))


def rank_rrf(dense, ce):
    rd = np.empty(len(dense), dtype=np.int64)
    rc = np.empty(len(ce), dtype=np.int64)
    rd[order(dense)] = np.arange(len(dense))
    rc[order(ce)] = np.arange(len(ce))
    return order(1.0 / (RRF_K + rd + 1) + 1.0 / (RRF_K + rc + 1))


def rank_weighted(dense, ce, weight):
    return order(z(dense) + weight * z(ce))


def rank_raw_weight(dense, ce, weight):
    return order(dense + weight * ce)


def mov(before, after, gold):
    gains = {d: 1.0 / math.log2(i + 2) for i, d in enumerate(after[:10]) if d in gold}
    prior = {d: 1.0 / math.log2(i + 2) for i, d in enumerate(before[:10]) if d in gold}
    den = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), 10))) or 1.0
    joined, left, kept = gains.keys() - prior.keys(), prior.keys() - gains.keys(), prior.keys() & gains.keys()
    return {
        "entrants": len(joined),
        "departures": len(left),
        "admission_ndcg": math.fsum(gains[d] for d in joined) / den,
        "departure_ndcg": -math.fsum(prior[d] for d in left) / den,
        "retained_ndcg": math.fsum(gains[d] - prior[d] for d in kept) / den,
    }


def macro(rows, field):
    by = defaultdict(list)
    for r in rows:
        by[r["domain"]].append(r[field])
    return float(np.mean([np.mean(v) for v in by.values()]))


def macro_array(rows, values):
    by = defaultdict(list)
    for r, v in zip(rows, values):
        by[r["domain"]].append(v)
    return float(np.mean([np.mean(v) for v in by.values()]))


def weighted_global(values, by_domain):
    return float(np.mean([np.mean(values[by_domain[d]]) for d in DOMAINS]))


def build(args):
    global SOURCE_SHA
    source = load(args.baseline)
    SOURCE_SHA = source.get("sha256")
    components = {key(r): r.get("component") for r in source["rows"]}
    banks = {}
    for fold in range(3):
        raw = load(args.crossfit / f"fold{fold}" / "held-retrieval.json.gz")
        zero = load(args.archive / f"native_crossfit_fold{fold}_zero_scores_20261203.json.gz")
        tuned = load(args.archive / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz")
        order_bank = load(args.archive / f"native_crossfit_fold{fold}_rankings_20261203.json.gz")
        zrows = {key(r): r for r in zero["rows"]}
        trows = {key(r): r for r in tuned["rows"]}
        orows = {key(r): r for r in order_bank["rows"]}
        for row in raw["rows"]:
            k = key(row)
            if k not in zrows or k not in trows or k not in orows:
                raise ValueError(f"Missing score row {k}")
            docs = list(row["docs"])
            if len(docs) != 100 or len(set(docs)) != 100:
                raise ValueError(f"Expected 100 unique candidates for {k}")
            if zrows[k]["docs"] != docs or trows[k]["docs"] != docs or orows[k]["dense"] != docs:
                raise ValueError(f"Candidate order differs for {k}")
            dense = np.asarray(row["dense"], dtype=np.float64)
            zero_scores = np.asarray([d["score"] for d in zrows[k]["documents"]], dtype=np.float64)
            tuned_scores = np.asarray([d["score"] for d in trows[k]["documents"]], dtype=np.float64)
            if (order(dense).tolist() != list(range(100))
                    or np.any(np.diff(dense) > 1e-12)) and args.strict_artifacts:
                raise ValueError(f"Dense bank is not in descending order for {k}")
            if orows[k]["ranks"]["tuned/fusion"] != [docs[i] for i in rank_fusion(dense, tuned_scores)]:
                raise ValueError(f"Tuned fusion does not replay for {k}")
            if orows[k]["ranks"]["tuned/ce"] != [docs[i] for i in rank_ce(tuned_scores)]:
                raise ValueError(f"Tuned CE does not replay for {k}")
            banks[k] = dict(
                domain=k[0], qid=k[1], fold=fold, docs=docs, dense=dense,
                zero=zero_scores, tuned=tuned_scores,
                model_inputs=np.asarray([d["model_inputs"] for d in trows[k]["documents"]]),
                input_tokens=np.asarray([d["input_tokens"] for d in trows[k]["documents"]]),
                component=components.get(k),
            )
    if len(banks) != 1211:
        raise ValueError(f"Expected 1211 topics, got {len(banks)}")
    return banks


def run(args, banks):
    start = perf_counter()
    gold = {}
    steps = {}
    for d in DOMAINS:
        gold[d] = load_qrels(args.data / d / "qrels_train.txt")
        steps[d] = read_steps(args.data / d / "qrels_steps_train.txt")
    rows = []
    for k in sorted(banks, key=lambda x: (DOMAINS.index(x[0]), x[1])):
        b = banks[k]
        d, q = b["domain"], b["qid"]
        if q not in gold[d]:
            raise ValueError(f"Missing qrels for {d}/{q}")
        rows.append(dict(b, gold=set(gold[d][q]), steps=steps[d].get(q, {})))
    by_domain = {d: np.array([i for i, r in enumerate(rows) if r["domain"] == d]) for d in DOMAINS}
    if any(not len(v) for v in by_domain.values()):
        raise ValueError("Every domain must have TRAIN topics")

    def evaluate(width):
        records = []
        for r in rows:
            dense = r["dense"][:width]
            zero = r["zero"][:width]
            tuned = r["tuned"][:width]
            docs = r["docs"][:width]
            rankings = {
                "dense": rank_dense(dense),
                "bge_zero": rank_ce(zero),
                "bge_tuned": rank_ce(tuned),
                "fusion_zero": rank_fusion(dense, zero),
                "fusion_tuned": rank_fusion(dense, tuned),
                "rrf": rank_rrf(dense, tuned),
                "fixed_ref30": rank_fixed_reference(r["dense"], r["tuned"], 30, width),
                "fixed_ref50": rank_fixed_reference(r["dense"], r["tuned"], 50, width),
                "fixed_ref75": rank_fixed_reference(r["dense"], r["tuned"], 75, width),
                "fixed_ref100": rank_fixed_reference(r["dense"], r["tuned"], 100, width),
                "fixed_d100_bK": rank_asym_reference(r["dense"], r["tuned"], width, 100, width),
                "fixed_b100_dK": rank_asym_reference(r["dense"], r["tuned"], width, width, 100),
            }
            out = {}
            for name, idx in rankings.items():
                ranking = [docs[i] for i in idx[:10]]
                hits = sum(doc in r["gold"] for doc in ranking)
                first = next((i for i, doc in enumerate(ranking, 1) if doc in r["gold"]), None)
                covered = sum(bool(set(ranking) & set(g)) for g in r["steps"].values())
                pos = {doc: 1.0 / math.log2(i + 2) for i, doc in enumerate(ranking) if doc in r["gold"]}
                out[name] = dict(
                    ndcg=ndcg(ranking, r["gold"]),
                    recall10=hits / len(r["gold"]) if r["gold"] else 0.0,
                    mrr=1.0 / first if first else 0.0,
                    step_coverage=covered / len(r["steps"]) if r["steps"] else None,
                    ranking=ranking,
                    positive_at={doc: pos[doc] for doc in pos},
                )
            available = sum(doc in r["gold"] for doc in docs)
            out["oracle"] = dict(
                ndcg=ideal(available, len(r["gold"])),
                recall10=min(available, 10) / len(r["gold"]),
                mrr=1.0 if available else 0.0,
                step_coverage=None,
                recall_k=available / len(r["gold"]),
            )
            r["_width"].append(dict(
                width=width,
                docs=docs,
                available=available,
                arms=out,
                cost=[int(r["model_inputs"][:width].sum()), int(r["input_tokens"][:width].sum())],
            ))
        return width, records

    for r in rows:
        r["_width"] = []

    outputs = {}
    for width in WIDTHS:
        print(f"[p0] evaluating width {width}", flush=True)
        evaluate(width)
    print("[p0] curves and decomposition", flush=True)

    # Flat scored rows for inference.
    scored = []
    for r in rows:
        rec = dict(domain=r["domain"], qid=r["qid"], fold=r["fold"], component=r["component"],
                   gold=sorted(r["gold"]), total_steps=len(r["steps"]), widths={})
        for w in r["_width"]:
            rec["widths"][str(w["width"])] = dict(
                available=w["available"], cost=w["cost"], docs=list(w["docs"]),
                ndcg={a: v["ndcg"] for a, v in w["arms"].items()},
                recall10={a: v.get("recall10") for a, v in w["arms"].items()},
                mrr={a: v.get("mrr") for a, v in w["arms"].items()},
                step_coverage={a: v.get("step_coverage") for a, v in w["arms"].items()},
                rankings={a: v["ranking"] for a, v in w["arms"].items() if "ranking" in v},
            )
        scored.append(rec)

    methods = ("dense", "bge_zero", "bge_tuned", "fusion_zero", "fusion_tuned", "rrf",
               "fixed_ref30", "fixed_ref50", "fixed_ref75", "fixed_ref100",
               "fixed_d100_bK", "fixed_b100_dK", "oracle")
    curve = {}
    for width in WIDTHS:
        cells = {}
        for name in methods:
            vals = [r["widths"][str(width)]["ndcg"][name] for r in scored]
            recalls = [r["widths"][str(width)]["recall10"][name] for r in scored]
            mrrs = [r["widths"][str(width)]["mrr"][name] for r in scored]
            cov = [r["widths"][str(width)]["step_coverage"][name] for r in scored
                   if r["widths"][str(width)]["step_coverage"][name] is not None]
            avail = [r["widths"][str(width)]["available"] for r in scored]
            costs = [r["widths"][str(width)]["cost"] for r in scored]
            cells[name] = dict(
                ndcg=macro_array(scored, vals),
                ndcg_per_domain={d: float(np.mean([scored[i]["widths"][str(width)]["ndcg"][name]
                                                   for i in by_domain[d]])) for d in DOMAINS},
                recall10=macro_array(scored, recalls),
                mrr=macro_array(scored, mrrs),
                step_coverage=float(np.mean(cov)) if cov else None,
                candidate_recall=float(np.mean([a / len(scored[i]["gold"]) for i, a in enumerate(avail)
                                                if scored[i]["gold"]])),
                available_mean=float(np.mean(avail)),
                bge_inputs=int(sum(c[0] for c in costs)),
                bge_tokens=int(sum(c[1] for c in costs)),
            )
        curve[str(width)] = cells

    # The original 30/100 values are the identity check for this replay.
    expected = {("30", "bge_tuned"): 0.2564383150559369,
                ("30", "fusion_tuned"): 0.2624164295770931,
                ("100", "bge_tuned"): 0.24314309636819081,
                ("100", "fusion_tuned"): 0.27169450248099764}
    mismatches = {f"{w}/{m}": curve[w][m]["ndcg"] - v for (w, m), v in expected.items()
                  if abs(curve[w][m]["ndcg"] - v) > 2e-8}
    if mismatches:
        raise ValueError(f"baseline identity check failed: {mismatches}")

    # nDCG decomposition against the 30-document reference, plus entrant provenance.
    decomposition = {}
    for width in WIDTHS:
        if width == 30:
            continue
        cells = {}
        for name in ("bge_zero", "bge_tuned", "fusion_zero", "fusion_tuned", "rrf",
                     "fixed_ref30", "fixed_ref50", "fixed_ref75", "fixed_ref100",
                     "fixed_d100_bK", "fixed_b100_dK"):
            comps = []
            provenance = Counter()
            for r in scored:
                before = r["widths"]["30"]["rankings"][name]
                after = r["widths"][str(width)]["rankings"][name]
                change = mov(before, after, set(r["gold"]))
                if abs(change["admission_ndcg"] + change["departure_ndcg"] + change["retained_ndcg"]
                       - (r["widths"][str(width)]["ndcg"][name] - r["widths"]["30"]["ndcg"][name])) > 1e-12:
                    raise ValueError("movement decomposition failed")
                comps.append((r["domain"], change))
                before_set, after_set = set(before), set(after)
                raw = r["widths"][str(width)]["docs"]
                for doc in after_set - before_set:
                    if doc in r["gold"]:
                        provenance["admitted_relevant_from_11_30" if raw.index(doc) < 30
                                   else "admitted_relevant_from_31_k"] += 1
                    else:
                        provenance["admitted_unjudged_from_11_30" if raw.index(doc) < 30
                                   else "admitted_unjudged_from_31_k"] += 1
                for doc in before_set - after_set:
                    provenance["departed_relevant" if doc in r["gold"] else "departed_unjudged"] += 1
            def domain_macro(field):
                return float(np.mean([
                    np.mean([c[field] for d, c in comps if d == domain]) for domain in DOMAINS
                ]))
            admission, departure, retained = (domain_macro("admission_ndcg"),
                                              domain_macro("departure_ndcg"),
                                              domain_macro("retained_ndcg"))
            cells[name] = dict(
                admission=admission,
                departure=departure,
                retained=retained,
                total=admission + departure + retained,
                observed_total=curve[str(width)][name]["ndcg"] - curve["30"][name]["ndcg"],
                query_unweighted_admission=float(np.mean([c["admission_ndcg"] for _, c in comps])),
                query_unweighted_departure=float(np.mean([c["departure_ndcg"] for _, c in comps])),
                query_unweighted_retained=float(np.mean([c["retained_ndcg"] for _, c in comps])),
                entrants=float(np.mean([c["entrants"] for _, c in comps])),
                departures=float(np.mean([c["departures"] for _, c in comps])),
                provenance=dict(provenance),
            )
        decomposition[str(width)] = cells

    # Candidate score tail: high-scoring unjudged documents and incumbent evidence.
    tails = {}
    for width in WIDTHS:
        cells = {name: [] for name in ("max_unjudged", "top5_unjudged_mean", "p95_unjudged",
                                       "min_relevant", "max_unjudged_minus_min_relevant",
                                       "unjudged_above_min_relevant", "has_relevant")}
        for r in rows:
            tuned = r["tuned"][:width]
            rel = np.asarray([d in r["gold"] for d in r["docs"][:width]])
            unj = tuned[~rel]
            rs = tuned[rel]
            if len(unj):
                cells["max_unjudged"].append(float(unj.max()))
                cells["top5_unjudged_mean"].append(float(np.sort(unj)[-5:].mean()))
                cells["p95_unjudged"].append(float(np.quantile(unj, .95)))
            cells["has_relevant"].append(bool(len(rs)))
            if len(rs):
                cells["min_relevant"].append(float(rs.min()))
                if len(unj):
                    cells["max_unjudged_minus_min_relevant"].append(float(unj.max() - rs.min()))
                    cells["unjudged_above_min_relevant"].append(int((unj > rs.min()).sum()))
        tails[str(width)] = {
            "max_unjudged_mean": float(np.mean(cells["max_unjudged"])),
            "top5_unjudged_mean": float(np.mean(cells["top5_unjudged_mean"])),
            "p95_unjudged_mean": float(np.mean(cells["p95_unjudged"])),
            "min_relevant_mean": float(np.mean(cells["min_relevant"])),
            "max_unjudged_minus_min_relevant_mean": float(np.mean(cells["max_unjudged_minus_min_relevant"])),
            "unjudged_above_min_relevant_mean": float(np.mean(cells["unjudged_above_min_relevant"])),
            "queries_with_relevant": int(sum(cells["has_relevant"])),
        }

    print("[p0] cross-fitted fixed weights", flush=True)
    # Cross-fitted global fixed weight in the equal-z family.
    grid = np.round(np.arange(0.0, 3.0001, .05), 2)
    weights = {}
    for width in (10, 30, 40, 50, 60, 75, 100):
        if str(width) not in curve:
            continue
        fold_pick, held_scores = {}, {}
        for fold in range(3):
            train_idx = [i for i, r in enumerate(scored) if r["fold"] != fold]
            held_idx = [i for i, r in enumerate(scored) if r["fold"] == fold]
            train_macro = []
            for w in grid:
                by = defaultdict(list)
                for i in train_idx:
                    r = rows[i]
                    ranking = [r["docs"][j] for j in rank_weighted(r["dense"][:width], r["tuned"][:width], w)[:10]]
                    by[r["domain"]].append(ndcg(ranking, r["gold"]))
                train_macro.append(float(np.mean([np.mean(v) for v in by.values()])))
            best = float(grid[int(np.argmax(train_macro))])
            fold_pick[str(fold)] = dict(weight=best, train_macro=max(train_macro))
            for i in held_idx:
                r = rows[i]
                ranking = [r["docs"][j] for j in rank_weighted(r["dense"][:width], r["tuned"][:width], best)[:10]]
                held_scores[i] = ndcg(ranking, r["gold"])
        vals = [held_scores[i] for i in range(len(scored))]
        oracle_macro = []
        for w in grid:
            by = defaultdict(list)
            for r in rows:
                ranking = [r["docs"][j] for j in rank_weighted(r["dense"][:width], r["tuned"][:width], w)[:10]]
                by[r["domain"]].append(ndcg(ranking, r["gold"]))
            oracle_macro.append(float(np.mean([np.mean(v) for v in by.values()])))
        weights[str(width)] = dict(
            cv_ndcg=macro_array(scored, vals),
            cv_by_query={f"{scored[i]['domain']}/{scored[i]['qid']}": float(held_scores[i])
                         for i in range(len(scored))},
            folds=fold_pick,
            oracle_weight=float(grid[int(np.argmax(oracle_macro))]),
            oracle_ndcg=max(oracle_macro),
            equal_weight_ndcg=curve[str(width)]["fusion_tuned"]["ndcg"],
        )

    print("[p0] query weight permutation", flush=True)
    # Shuffle the query-specific raw coefficient implied by equal-z fusion.
    shuffle = {}
    for width in (30, 100):
        lam = {}
        base_scores = {}
        for r in rows:
            q = (r["domain"], r["qid"])
            lam[q] = float(r["dense"][:width].std() / max(r["tuned"][:width].std(), 1e-12))
            idx = rank_raw_weight(r["dense"][:width], r["tuned"][:width], lam[q])
            ranking = [r["docs"][j] for j in idx[:10]]
            base_scores[q] = ndcg(ranking, r["gold"])
        if abs(mean(base_scores.values()) - 0) < 0:  # keep the branch simple
            pass
        row_of = {(r["domain"], r["qid"]): r for r in rows}
        per_domain = {}
        for d in DOMAINS:
            qs = [q for q in lam if q[0] == d]
            rng = np.random.default_rng(20261213)
            trial = []
            for _ in range(200):
                perm = dict(zip(qs, rng.permutation([lam[q] for q in qs])))
                by = []
                for q in qs:
                    r = row_of[q]
                    ranking = [r["docs"][j] for j in rank_raw_weight(r["dense"][:width], r["tuned"][:width], perm[q])[:10]]
                    by.append(ndcg(ranking, r["gold"]))
                trial.append(float(np.mean(by)))
            per_domain[d] = dict(original=float(np.mean([base_scores[q] for q in qs])),
                                 shuffled_mean=float(np.mean(trial)),
                                 shuffled_sd=float(np.std(trial)),
                                 shuffled_ci95=np.quantile(trial, [.025, .975]).tolist())
        # Global permutations, then domain-macro distribution.
        rng = np.random.default_rng(20261213)
        qs = list(lam)
        global_trials = []
        for _ in range(1000):
            perm = dict(zip(qs, rng.permutation([lam[q] for q in qs])))
            by = defaultdict(list)
            for q in qs:
                r = row_of[q]
                ranking = [r["docs"][j] for j in rank_raw_weight(r["dense"][:width], r["tuned"][:width], perm[q])[:10]]
                by[q[0]].append(ndcg(ranking, r["gold"]))
            global_trials.append(float(np.mean([np.mean(v) for v in by.values()])))
        shuffle[str(width)] = dict(
            global_shuffled_mean=float(np.mean(global_trials)),
            global_shuffled_sd=float(np.std(global_trials)),
            global_shuffled_ci95=np.quantile(global_trials, [.025, .975]).tolist(),
            original=macro_array(scored, [base_scores[(r["domain"], r["qid"])] for r in scored]),
            global_shuffled=float(np.mean(global_trials)),
            per_domain=per_domain,
        )

    print("[p0] paired bootstrap", flush=True)
    # Paired uncertainty for the primary width comparisons.
    from analyze_bright_boundary_transfer import paired_intervals
    primary = {}
    for width in WIDTHS:
        if width == 30:
            continue
        diffs = np.array([[scored[i]["widths"][str(width)]["ndcg"][m]
                           - scored[i]["widths"]["30"]["ndcg"][m] for m in
                           ("bge_zero", "bge_tuned", "fusion_zero", "fusion_tuned", "rrf",
                            "fixed_ref30", "fixed_ref50", "fixed_ref75", "fixed_ref100",
                            "fixed_d100_bK", "fixed_b100_dK")]
                          for i in range(len(scored))])
        groups = [by_domain[d] for d in DOMAINS]
        inf = paired_intervals(scored, groups, diffs, list(DOMAINS),
                               ["bge_zero", "bge_tuned", "fusion_zero", "fusion_tuned", "rrf",
                                "fixed_ref30", "fixed_ref50", "fixed_ref75", "fixed_ref100",
                                "fixed_d100_bK", "fixed_b100_dK"],
                               [r["component"] for r in scored])
        primary[str(width)] = inf

    payload = dict(
        meta=dict(questions=len(rows), domains=list(DOMAINS), widths=list(WIDTHS),
                  reference_width=30, strict_artifacts=bool(args.strict_artifacts),
                  source_sha256=SOURCE_SHA, source_file=str(args.baseline)),
        curve=curve,
        decomposition=decomposition,
        tails=tails,
        weights=weights,
        weight_shuffle=shuffle,
        paired_vs_30=primary,
        rows=scored,
        wall_seconds=perf_counter() - start,
        identity_check={f"{w}/{m}": expected[(w, m)] for w, m in expected},
        caveat=("Unjudged documents are not confirmed negatives. Tail statistics count every "
                "non-gold candidate as unjudged, including documents excluded from the pooled "
                "qrels. Manual adjudication is required before a mechanism claim."),
    )
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("results/analysis"))
    p.add_argument("--crossfit", type=Path, default=Path("D:/RETECO/experiments/native-crossfit-20261203"))
    p.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    p.add_argument("--baseline", type=Path,
                   default=Path("results/analysis/deep_cutoff_bge_base_20261213.json.gz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--widths", default="", help="comma-separated override for a smoke run")
    p.add_argument("--strict-artifacts", action="store_true", default=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"Use a fresh output path: {args.output}")
    if args.widths:
        global WIDTHS
        WIDTHS = tuple(int(x) for x in args.widths.split(","))
    print(f"[p0] reading bank for {len(WIDTHS)} widths: {WIDTHS}", flush=True)
    banks = build(args)
    print(f"[p0] loaded {len(banks)} topics", flush=True)
    payload = run(args, banks)
    save(args.output, payload)
    print(json.dumps(dict(output=str(args.output), questions=payload["meta"]["questions"],
                          wall_seconds=payload["wall_seconds"],
                          macros={str(w): payload["curve"][str(w)]["fusion_tuned"]["ndcg"] for w in WIDTHS}),
                     indent=2))


if __name__ == "__main__":
    main()
