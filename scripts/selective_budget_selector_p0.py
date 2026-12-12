"""Test whether cheap top-30 score-shape features can allocate BGE budget.

Policy: choose either 30 or 100 BGE documents per query.  At an average budget
of 70, 4/7 of queries should get 100.  Features use only the dense top-100 and
the tuned-BGE top-30, i.e. no deep BGE scores.  Cross-fitted by the same three
folds as the P0 analysis.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_candidate_width_p0 as p0
import selective_deep_scoring_p0 as sel

ARCHIVE = Path("results/analysis")
BUDGETS = tuple(range(30, 101))
TARGET_COST = 70.0
P100 = (TARGET_COST - 30.0) / 70.0


def features(r):
    d = np.asarray(r["dense"], dtype=np.float64)
    c = np.asarray(r["tuned"], dtype=np.float64)
    d30, c30 = d[:30], c[:30]
    rd = np.argsort(-d30, kind="stable")
    rc = np.argsort(-c30, kind="stable")
    rdr = np.empty(30, dtype=np.int64)
    rcr = np.empty(30, dtype=np.int64)
    rdr[rd] = np.arange(30)
    rcr[rc] = np.arange(30)
    return [
        float(d30.mean()), float(d30.std()), float(d30[0] - d30[9]),
        float(d30[0] - d30[-1]), float(d30[-1] - d[30]),
        float(d[30:100].mean()), float(d[30:100].std()),
        float(c30.mean()), float(c30.std()), float(c30[0] - c30[9]),
        float(c30[0] - c30[-1]),
        float(np.corrcoef(d30, c30)[0, 1]),
        float(np.mean(np.abs(rdr - rcr))),
        float(len(set(rd[:10]) & set(rc[:10])) / 10.0),
        float(d30.std() / max(c30.std(), 1e-9)),
    ]


def ycurve(rows):
    ys = np.zeros((len(rows), len(BUDGETS)), dtype=np.float64)
    for i, r in enumerate(rows):
        d, c, docs, gold = r["dense"], r["tuned"], r["docs"], r["gold"]
        for j, b in enumerate(BUDGETS):
            idx = list(range(b))
            rank = p0.rank_fusion(d[idx], c[idx])[:10]
            ys[i, j] = p0.ndcg([docs[k] for k in rank], gold)
    return ys


def macro(rows, values):
    return float(np.mean([
        np.mean([values[i] for i, r in enumerate(rows) if r["domain"] == d])
        for d in p0.DOMAINS
    ]))


def curve(rows, ys):
    return np.array([macro(rows, ys[:, j]) for j in range(len(BUDGETS))])


def policy_eval(rows, ys, budgets):
    vals = np.array([ys[i, BUDGETS.index(int(b))] for i, b in enumerate(budgets)])
    return dict(
        ndcg=macro(rows, vals),
        query_mean=float(vals.mean()),
        avg_budget=float(np.mean(budgets)),
        per_domain={d: float(np.mean([vals[i] for i, r in enumerate(rows) if r["domain"] == d]))
                    for d in p0.DOMAINS},
    )


def fixed_at(curve_vals, cost):
    return float(np.interp(cost, BUDGETS, curve_vals))


def fit_scores(train_rows, train_delta, test_rows, kind):
    Xtr = np.array([features(r) for r in train_rows], dtype=np.float64)
    Xte = np.array([features(r) for r in test_rows], dtype=np.float64)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if kind == "ridge":
        model = Ridge(alpha=10.0).fit(Xtr, train_delta)
        return model.predict(Xte)
    if kind == "logit":
        y = (train_delta > 0).astype(int)
        model = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(Xtr, y)
        return model.decision_function(Xte)
    raise ValueError(kind)


def bootstrap(rows, vals, ref, groups, n=5000, seed=17):
    rng = np.random.default_rng(seed)
    diffs = vals - ref
    out = {}
    by_domain = {d: np.array([i for i, r in enumerate(rows) if r["domain"] == d]) for d in p0.DOMAINS}
    for name, gs in (("query", [np.arange(len(rows))]), ("domain", [by_domain[d] for d in p0.DOMAINS])):
        stats = []
        for _ in range(n):
            if name == "query":
                idx = rng.choice(len(rows), len(rows), replace=True)
                stats.append(diffs[idx].mean())
            else:
                ds = rng.choice(len(gs), len(gs), replace=True)
                stats.append(np.mean([diffs[gs[k]].mean() for k in ds]))
        out[name] = [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]
    return out


def run():
    rows = sel.build_rows()
    ys = ycurve(rows)
    cur = curve(rows, ys)
    base70 = policy_eval(rows, ys, [70] * len(rows))
    print("fixed70 %.6f" % base70["ndcg"], flush=True)

    result = dict(
        meta=dict(rows=len(rows), target_cost=TARGET_COST, p100=P100,
                  policy="choose 30 or 100 BGE docs; threshold cross-fitted",
                  baseline_fixed70=base70["ndcg"]),
        fixed={str(b): float(cur[j]) for j, b in enumerate(BUDGETS)},
        arms={},
    )

    preds = {}
    for kind in ("ridge", "logit"):
        score = np.zeros(len(rows))
        for fold in range(3):
            tr = [i for i, r in enumerate(rows) if r["fold"] != fold]
            te = [i for i, r in enumerate(rows) if r["fold"] == fold]
            delta = ys[tr, BUDGETS.index(100)] - ys[tr, BUDGETS.index(30)]
            score[te] = fit_scores([rows[i] for i in tr], delta, [rows[i] for i in te], kind)
        preds[kind] = score
        # threshold from training-fold scores, applied per fold
        budgets = np.full(len(rows), 30, dtype=int)
        for fold in range(3):
            tr = np.array([i for i, r in enumerate(rows) if r["fold"] != fold])
            te = np.array([i for i, r in enumerate(rows) if r["fold"] == fold])
            thr = np.quantile(score[tr], 1.0 - P100)
            budgets[te] = np.where(score[te] >= thr, 100, 30)
        ev = policy_eval(rows, ys, budgets)
        ev["matched_fixed"] = fixed_at(cur, ev["avg_budget"])
        ev["delta_matched"] = ev["ndcg"] - ev["matched_fixed"]
        ev["delta_fixed70"] = ev["ndcg"] - base70["ndcg"]
        vals = np.array([ys[i, BUDGETS.index(int(b))] for i, b in enumerate(budgets)])
        ref = np.array([ys[i, BUDGETS.index(70)] for i in range(len(rows))])
        ev["ci_vs_fixed70"] = bootstrap(rows, vals, ref, None)
        ev["n100"] = int((budgets == 100).sum())
        result["arms"][kind] = ev
        print(kind, json.dumps({k: v for k, v in ev.items() if k != "per_domain"}, indent=2), flush=True)

    # oracle 30/100 at the same fraction: upper bound on selector value
    delta_true = ys[:, BUDGETS.index(100)] - ys[:, BUDGETS.index(30)]
    k = int(round(P100 * len(rows)))
    order = np.argsort(-delta_true)
    ob = np.full(len(rows), 30, dtype=int)
    ob[order[:k]] = 100
    oracle = policy_eval(rows, ys, ob)
    oracle["matched_fixed"] = fixed_at(cur, oracle["avg_budget"])
    oracle["delta_matched"] = oracle["ndcg"] - oracle["matched_fixed"]
    result["oracle_30_100"] = oracle
    print("oracle", json.dumps({k: v for k, v in oracle.items() if k != "per_domain"}, indent=2), flush=True)

    p0.save(ARCHIVE / "selective_budget_selector_p0_20261213.json.gz", result)
    print("saved", flush=True)


if __name__ == "__main__":
    run()
