"""Cost-accuracy curve for selective deep BGE scoring.

The dense top-100 and the tuned BGE top-100 are already frozen. For a budget of
30+m BGE documents, score the dense top 30 plus the next m dense documents and
rerank only that pool. This is the "contiguous deep scoring" policy. An
"oracle extras" arm selects the m highest-BGE documents from dense ranks 31-100
and is an upper bound, not deployable.
"""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import eval_candidate_width_p0 as p0

WIDTHS = (0, 5, 10, 20, 30, 40, 50, 70)
ARCHIVE = Path("results/analysis")
CROSSFIT = Path("D:/RETECO/experiments/native-crossfit-20261203")
DATA = Path("D:/RETECO/data/track1_tempo")


def load_qrels(path):
    return p0.load_qrels(path)


def build_rows():
    rows = []
    for fold in range(3):
        held = json.load(gzip.open(CROSSFIT / f"fold{fold}" / "held-retrieval.json.gz", "rt"))["rows"]
        tuned = json.load(gzip.open(ARCHIVE / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz", "rt"))["rows"]
        tmap = {(r["domain"], r["qid"]): r for r in tuned}
        gold = {d: load_qrels(DATA / d / "qrels_train.txt") for d in p0.DOMAINS}
        for r in held:
            t = tmap[(r["domain"], r["qid"])]
            assert t["docs"] == r["docs"], (r["domain"], r["qid"])
            scores = np.asarray([d["score"] for d in t["documents"]], dtype=np.float64)
            rows.append(dict(domain=r["domain"], qid=r["qid"], fold=fold,
                             docs=r["docs"], dense=np.asarray(r["dense"], dtype=np.float64),
                             tuned=scores, gold=set(gold[r["domain"]][r["qid"]])))
    assert len(rows) == 1211, len(rows)
    return rows


def macro(rows, values):
    return float(np.mean([
        np.mean([values[i] for i, r in enumerate(rows) if r["domain"] == d])
        for d in p0.DOMAINS
    ]))


def run():
    rows = build_rows()
    out = {}
    for m in WIDTHS:
        fusion, oracle = [], []
        for r in rows:
            dense, tuned, docs = r["dense"], r["tuned"], r["docs"]
            idx = list(range(30)) + list(range(30, 30 + m))
            fusion.append(p0.ndcg([docs[i] for i in p0.rank_fusion(dense[idx], tuned[idx])[:10]], r["gold"]))
            if m:
                deep = list(range(30, 100))
                chosen = sorted(deep, key=lambda i: -tuned[i])[:m]
                oidx = list(range(30)) + chosen
                oracle.append(p0.ndcg([docs[i] for i in p0.rank_fusion(dense[oidx], tuned[oidx])[:10]], r["gold"]))
            else:
                oracle.append(fusion[-1])
        out[str(30 + m)] = dict(
            budget_bge=30 + m,
            fusion=macro(rows, fusion),
            oracle_extras=macro(rows, oracle),
            per_domain_fusion={
                d: float(np.mean([fusion[i] for i, r in enumerate(rows) if r["domain"] == d]))
                for d in p0.DOMAINS
            },
        )
        print(f"budget={30+m:3d} fusion={out[str(30+m)]['fusion']:.6f} "
              f"oracle_extras={out[str(30+m)]['oracle_extras']:.6f}", flush=True)

    payload = dict(meta=dict(
        policy="dense top30 + next m dense ranks, BGE scored only there",
        oracle="top m by BGE among dense 31-100 (non-deployable upper bound)",
        rows=len(rows), folds=[0, 1, 2],
    ), curve=out)
    p0.save(ARCHIVE / "selective_deep_scoring_p0_20261213.json.gz", payload)
    print(json.dumps({k: (v["fusion"], v["oracle_extras"]) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    run()
