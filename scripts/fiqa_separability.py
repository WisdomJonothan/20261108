"""Measure whether FiQA deep positives are separable under BGE.

A deep relevant document is a judged-relevant document at first-stage rank
31--100.  We ask (a) how many such documents enter the full-100 equal-z
top-10 and (b) how often BGE scores a deep positive above a shallow non-gold
document.  The latter is reported pair-weighted and as a query macro so the
two common aggregation choices are visible.
"""

import gzip
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
QRELS = Path("D:/RETECO/data/fiqa/qrels/test.tsv")

REPORTS = {
    "mxbai": (ROOT / "results/analysis/fiqa_untouched_20261213.json.gz", "dense"),
    "bm25": (ROOT / "results/analysis/bm25_fiqa_v2_20261213.json.gz", "dense"),
}


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def read_qrels():
    qrels = {}
    for line in QRELS.read_text(encoding="utf-8").splitlines()[1:]:
        qid, docid, grade = line.split("\t")
        if int(grade) > 0:
            qrels.setdefault(qid, set()).add(docid)
    return qrels


def zscore(values):
    values = np.asarray(values, dtype=np.float64)
    return (values - values.mean()) / (values.std() + 1e-12)


def main():
    qrels = read_qrels()
    out = {
        "dataset": "FiQA test (untouched)",
        "queries": 648,
        "metric": "official ndcg_cut_10, linear gain",
        "definitions": {
            "deep": "judged-relevant document at first-stage rank 31-100",
            "entered_top10": "deep document in the full-100 equal-z fusion top-10",
            "win_rate": "BGE(deep positive) > BGE(shallow non-gold), ranks 1-30",
        },
        "arms": {},
    }
    for name, (path, score_key) in REPORTS.items():
        rows = load(path)["rows"]
        deep_total = 0
        deep_queries = 0
        entered = 0
        pair_wins = 0
        pair_total = 0
        macro = []
        for row in rows:
            docs = [str(doc) for doc in row["docs"]]
            relevant = qrels.get(str(row["qid"]), set())
            deep = [i for i, doc in enumerate(docs) if i >= 30 and doc in relevant]
            shallow_non_gold = [
                i for i, doc in enumerate(docs[:30]) if doc not in relevant
            ]
            deep_total += len(deep)
            deep_queries += int(bool(deep))
            fusion = zscore(row[score_key]) + zscore(row["bge"])
            top10 = set(np.argsort(-fusion)[:10].tolist())
            entered += sum(1 for i in deep if i in top10)
            if deep and shallow_non_gold:
                wins = sum(
                    row["bge"][i] > row["bge"][j]
                    for i in deep
                    for j in shallow_non_gold
                )
                pairs = len(deep) * len(shallow_non_gold)
                pair_wins += wins
                pair_total += pairs
                macro.append(wins / pairs)
        out["arms"][name] = {
            "queries_with_deep_relevant": deep_queries,
            "deep_relevant_documents": deep_total,
            "deep_entered_fusion_top10": entered,
            "deep_entry_share": entered / deep_total if deep_total else None,
            "bge_win_vs_shallow_non_gold_pair_weighted": (
                pair_wins / pair_total if pair_total else None
            ),
            "bge_win_vs_shallow_non_gold_query_macro": float(np.mean(macro))
            if macro
            else None,
            "pairs": pair_total,
        }
        print(name, out["arms"][name], flush=True)
    target = ROOT / "results/analysis/fiqa_separability_20261213.json"
    target.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
