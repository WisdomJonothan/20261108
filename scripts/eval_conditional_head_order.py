"""Compare three fitting objectives when the ten retrieved documents stay fixed."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from analyze_bright_boundary_transfer import paired_intervals
from audit_grade_budget_reallocation import value
from conditional_residual_retrieval import file_sha, load, save
from eval_fixed_ten_inversions import LEFT, RIGHT, candidates, graded_pairs, source_protection
from eval_full_head_evidence_budget import DISCOUNT, PANELS, evaluation_labels, key, reader_rows
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


SOURCES = {
    "reteco-183": ("reading_width_183_20261212/frozen/width-predictions.json.gz",
                   "evidence_reading_width_183_lock_20261212.json.gz"),
    "reteco-242": ("evidence_reading_width_242_three_pass_predictions_20261212.json.gz",
                   "evidence_reading_width_242_lock_20261211.json.gz"),
    "musique": ("reading_width_musique_20261212/frozen/predictions.json.gz",
                "external_evidence_width_musique_lock_20261212.json.gz"),
    "multihop_news": ("external_evidence_width_multihop_news_predictions_20261212.json.gz",
                      "external_evidence_width_multihop_news_lock_20261212.json.gz"),
}
SIZE = 10
SUBSETS = ((np.arange(1 << SIZE)[:, None] >> np.arange(SIZE)) & 1).astype(float)
BY_COUNT = [SUBSETS[SUBSETS.sum(axis=1) == m] for m in range(SIZE + 1)]
PENALTY = .05


def normalize(x):
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / max(x.std(), 1e-8)


def features(base, bank, source):
    def source_rank(name):
        positions = {doc: i+1 for i,doc in enumerate(source[name])}
        return [1/(60+positions[d]) if d in positions else 0. for d in base]

    direct = normalize([bank[d]["direct"] for d in base])
    verified = normalize([value(bank[d], "verified") for d in base])
    return np.column_stack((DISCOUNT, direct, verified, source_rank("upstream"),
                            source_rank("pointwise"), [int(bank[d]["verified"]) for d in base]))


def prepare(archive, work, assignment, cross_guard):
    output, locks = {}, {}
    for panel, (source, lock) in SOURCES.items():
        setup = SimpleNamespace(source=archive/source, lock=archive/lock, panel=panel,
                                measurement=work/panel/"reasoned-60.json")
        previous = load(archive/f"{panel}_fixed_ten_inversions_predictions_20261212.json.gz")
        if digest(previous["rows"]) != previous["rows_sha256"] or previous["source_sha256"] != file_sha(setup.source):
            raise ValueError(f"{panel} earlier inversion result differs from its inputs")
        rows = []
        for original, input_row in zip(previous["rows"], reader_rows(setup), strict=True):
            row, upstream, base, grades, _, corpus_sha, label_sha = input_row
            if key(row) != key(original) or base != original["base"] or len(set(base)) != SIZE:
                raise ValueError(f"{panel} original candidate membership changed")
            component = assignment[key(row)] if panel.startswith("reteco") else None
            record = dict(domain=row["domain"], qid=row["qid"], base=base, component=component,
                          input=features(base, grades, upstream), guarded=original["ranks"]["guarded"],
                          inversions=original["moves"])
            if cross_guard:
                raw = np.asarray([[grades[d]["direct"],value(grades[d],"verified")] for d in base])
                same_direction = (raw[RIGHT] > raw[LEFT]).all(axis=1)
                record["eligible_pairs"] = same_direction & ~source_protection(
                    base,upstream["upstream"],upstream["pointwise"])
            rows.append(record)
        if len(rows) != PANELS[panel] or len({key(r) for r in rows}) != len(rows):
            raise ValueError(f"{panel} query roster changed")
        output[panel] = rows
        locks[panel] = dict(source_sha256=file_sha(setup.source), lock_sha256=file_sha(setup.lock),
                            corpus_sha256=corpus_sha, labels_sha256=label_sha)
    return output, locks


def conditional_fit(x, y, weights):
    order = y.sum(axis=1).astype(int)
    blocks = []
    for m in range(1, SIZE):
        keep = order == m
        if keep.any():
            values = np.einsum("sd,qdp->qsp", BY_COUNT[m], x[keep])
            actual = np.einsum("qd,qdp->qp", y[keep], x[keep])
            blocks.append((values, actual, weights[keep]))

    def objective(beta):
        loss = PENALTY/2 * beta @ beta
        grad = PENALTY * beta
        for choices, truth, w in blocks:
            logits = choices @ beta
            normalizer = logsumexp(logits, axis=1)
            posterior = np.exp(logits - normalizer[:, None])
            expected = np.einsum("qs,qsp->qp", posterior, choices)
            loss += w @ (normalizer - truth @ beta)
            grad += w @ (expected - truth)
        return loss, grad

    fit = minimize(objective, np.zeros(x.shape[-1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"Conditional ranking estimator did not converge: {fit.message}")
    return fit.x


def fit(r, gold):
    full = np.array([item["input"] for item in r])
    targets = np.array([[doc in gold[key(item)] for doc in item["base"]] for item in r], dtype=int)
    counts = Counter(row["domain"] for row in r)
    weights = np.array([1 / counts[row["domain"]] for row in r])
    weights /= weights.sum()
    scaler = StandardScaler().fit(full.reshape(-1, full.shape[-1]), sample_weight=np.repeat(weights, SIZE))
    x = scaler.transform(full.reshape(-1, full.shape[-1])).reshape(full.shape)
    pointwise = LogisticRegression(C=1/PENALTY, max_iter=200).fit(
        x.reshape(-1, x.shape[-1]), targets.ravel(), sample_weight=np.repeat(weights/SIZE, SIZE))
    dx, dy, dw = [], [], []
    a,b = np.triu_indices(SIZE, 1)
    for values, relevance, w in zip(x, targets, weights, strict=True):
        unequal = relevance[a] != relevance[b]
        if unequal.any():
            difference = values[a[unequal]] - values[b[unequal]]
            dx.extend((difference, -difference))
            dy.extend((relevance[a[unequal]], relevance[b[unequal]]))
            dw.extend([w / (2 * unequal.sum())] * (2 * unequal.sum()))
    pairwise = LogisticRegression(C=1/PENALTY, fit_intercept=False, max_iter=200).fit(
        np.concatenate(dx), np.concatenate(dy), sample_weight=dw)
    params = dict(pooled=pointwise.coef_[0], pairwise=pairwise.coef_[0],
                  conditional=conditional_fit(x, targets, weights))
    prior = np.bincount(targets.sum(axis=1), weights=weights, minlength=SIZE+1)
    return scaler, params, prior


def marginals(logits, count_prior):
    posterior = np.zeros(SIZE)
    for probability, subset in zip(count_prior, BY_COUNT, strict=True):
        logits_subset = subset @ logits
        weights = np.exp(logits_subset - logsumexp(logits_subset))
        posterior += probability * (weights @ subset)
    return posterior


def freeze(args):
    start = perf_counter()
    assigned = json.loads((args.archive/"native_crossfit_assignment_20261203.json").read_text(encoding="utf-8"))
    if digest(assigned["rows"]) != assigned["sha256"]:
        raise ValueError("Canonical TRAIN components changed")
    components = {key(r): r["component"] for r in assigned["rows"]}
    panels, locks = prepare(args.archive, args.work, components, args.cross_existing_guard)
    native = [p for p in PANELS if p.startswith("reteco")]
    by_domain = {d:load_qrels(args.data_root/d/"qrels_train.txt")
                 for d in {r["domain"] for p in native for r in panels[p]}}
    gold = {key(r):by_domain[r["domain"]][r["qid"]] for p in native for r in panels[p]}
    order, reversed_pairs, counts = candidates()
    packets, fits = {}, {}
    for panel, rows in panels.items():
        excluded = {r["component"] for r in rows} if panel in native else set()
        train = [r for p in native if p != panel for r in panels[p] if r["component"] not in excluded]
        scaler, params, prior = fit(train,gold)
        fits[panel] = dict(queries=len(train),query_ids=[key(r) for r in train],
                           scale=scaler.scale_.tolist(), location=scaler.mean_.tolist(),
                           coefficients={name:theta.tolist() for name,theta in params.items()},
                           count_prior=prior.tolist())
        out = []
        for row in rows:
            base = row["base"]
            decisions = {"base":base, "guarded":row["guarded"]}
            x = scaler.transform(row["input"])
            for name, coeff in params.items():
                p = marginals(x @ coeff, prior)
                utilities = p[order] @ DISCOUNT
                # The bounded arm can always leave the original ranking alone.
                bounded = int(np.argmax(utilities))
                exact = int(np.argmax(np.where(counts == row["inversions"], utilities, -np.inf)))
                decisions[name+"_bounded"] = [base[i] for i in order[bounded]]
                decisions[name+"_matched"] = [base[i] for i in order[exact]]
                if args.cross_existing_guard:
                    valid = ((counts == row["inversions"])
                             & ~(reversed_pairs & ~row["eligible_pairs"]).any(axis=1))
                    if not valid.any() or not any(
                            list(order[j]) == [base.index(d) for d in row["guarded"]]
                            for j in np.flatnonzero(valid)):
                        raise ValueError("The original guard's same-count order is infeasible")
                    guarded = int(np.argmax(np.where(valid, utilities, -np.inf)))
                    decisions["protected_"+name+"_matched"] = [base[i] for i in order[guarded]]
            out.append({k:row[k] for k in ("domain","qid","base","inversions")} | dict(ranks=decisions))
        packets[panel] = dict(panel=panel, rows=out, rows_sha256=digest(out), **locks[panel])
    save(args.output, dict(panels=packets, fits=fits, component_lock_sha256=assigned["sha256"],
                          freeze_seconds=perf_counter()-start))


def score(args):
    from pytrec_eval import RelevanceEvaluator

    start = perf_counter()
    predictions = load(args.predictions)
    output = {}
    differences = (("conditional_matched","pooled_matched"), ("conditional_matched","pairwise_matched"),
                   ("conditional_matched","guarded"), ("conditional_matched","base"),
                   ("conditional_bounded","base"), ("pooled_bounded","base"), ("pairwise_bounded","base"))
    for panel, packet in predictions["panels"].items():
        names = list(packet["rows"][0]["ranks"])
        contrasts = list(differences)
        if "protected_conditional_matched" in names:
            contrasts.extend((f"protected_{arm}_matched","guarded") for arm in ("conditional","pairwise","pooled"))
            contrasts.extend((f"protected_{arm}_matched",f"{arm}_matched")
                             for arm in ("conditional","pairwise","pooled"))
        label_setup = SimpleNamespace(data_root=args.data_root if panel.startswith("reteco") else args.external,
                                      archive=args.archive)
        gold = evaluation_labels(packet,label_setup)
        grouped = defaultdict(list)
        rows, clusters = [], []
        for row in packet["rows"]:
            d,q = key(row)
            base, positive = row["base"], gold[d,q]
            ranks = row["ranks"]
            if any(set(r) != set(base) or len(r) != SIZE for r in ranks.values()):
                raise ValueError("A policy changed fixed top-ten membership")
            swaps = {name:graded_pairs(base,r,positive) for name,r in ranks.items()}
            if any(m["flips"] > 3 or (a.endswith("_matched") and m["flips"] != row["inversions"])
                   for a,m in swaps.items()):
                raise ValueError("A policy broke its inversion count")
            grouped[d].append(len(rows))
            rows.append(dict(domain=d,qid=q,values={a:ndcg_at_k(r,positive) for a,r in ranks.items()},swaps=swaps))
            support = ["doc:"+doc for doc in sorted(positive)]
            if panel.startswith("reteco"):
                support += ["family:"+q.rsplit("_",1)[0]]
            clusters.append(dict(corpus_sha256=packet["corpus_sha256"] or d,positive_ids=support))
        verified = 0
        for domain, indices in grouped.items():
            domain_gold = {str(rows[i]["qid"]):dict.fromkeys(gold[domain,rows[i]["qid"]],1)
                           or {"__no_judgments__":0} for i in indices}
            evaluator = RelevanceEvaluator(domain_gold, {"ndcg_cut.10"})
            for arm in names:
                run = {str(rows[i]["qid"]):{doc:SIZE-j for j,doc in enumerate(packet["rows"][i]["ranks"][arm])}
                       for i in indices}
                exact = evaluator.evaluate(run)
                if set(exact) != set(run) or any(abs(exact[str(rows[i]["qid"])]["ndcg_cut_10"]
                                                   -rows[i]["values"][arm]) > 1e-12 for i in indices):
                    raise ValueError(f"Second scorer disagrees on {panel}/{domain}/{arm}")
                verified += len(indices)
        delta = np.asarray([[r["values"][a]-r["values"][b] for a,b in contrasts] for r in rows])
        paired = paired_intervals(clusters,[np.array(indices) for indices in grouped.values()],delta,
                                  list(grouped),[f"{a}_vs_{b}" for a,b in contrasts])
        macro = {a:mean(mean(rows[i]["values"][a] for i in idx) for idx in grouped.values()) for a in names}
        moves = {a:{k:sum(r["swaps"][a][k] for r in rows) for k in rows[0]["swaps"][a]} for a in names}
        output[panel] = dict(rows=rows,macro=macro,paired=paired,moves=moves,independently_verified=verified)
        print(panel,macro,flush=True)
    save(args.output, dict(panels=output,predictions_sha256=file_sha(args.predictions),
                          freeze_seconds=predictions["freeze_seconds"],score_seconds=perf_counter()-start,
                          model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for stage, paths in (("freeze",("archive","work","data-root","output")),
                         ("score",("archive","data-root","external","predictions","output"))):
        p = stages.add_parser(stage)
        for path in paths:
            p.add_argument("--"+path,type=Path,required=True)
        if stage == "freeze":
            p.add_argument("--cross-existing-guard",action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    {"freeze":freeze,"score":score}[args.stage](args)
