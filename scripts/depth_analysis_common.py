"""Shared helpers for the depth diagnostics.

All metrics use trec_eval-style nDCG@10 with linear gains and the *full*
qrels ideal DCG.  Rows from the Qwen reports use ``bge`` as the reranker
score field (the report format is shared with BGE), so callers must say which
report a row came from instead of inferring the model from a column name.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np

QRELS = {
    "scifact": ("D:/RETECO/experiments/second-retriever-scifact-20261203/scifact.zip", "scifact/qrels/test.tsv"),
    "nfcorpus": ("D:/RETECO/experiments/source-corroboration-nfcorpus-20261203/nfcorpus.zip", "nfcorpus/qrels/test.tsv"),
    "fiqa": ("D:/RETECO/data/fiqa/qrels/test.tsv", None),
    "scidocs": ("/homeC/wujiaheng/RETECO/incoming/scidocs.zip", "scidocs/qrels/test.tsv"),
}


def load_json(path: Path | str) -> dict:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def read_qrels(path, member=None):
    """Read a qrels TSV, optionally from a member of a zip archive."""
    if member is None:
        with open(path, encoding="utf-8") as stream:
            lines = stream.read().splitlines()
    else:
        with zipfile.ZipFile(path) as archive:
            lines = archive.read(member).decode("utf-8").splitlines()
    out = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        qid, docid, grade = line.split("	")[:3]
        out.setdefault(str(qid), {})[str(docid)] = int(grade)
    return out


def load_qrels(dataset, path=None):
    """Load full official qrels.

    ``path`` may be a qrels TSV or ``archive.zip::member``.  An explicit path
    is preferred so cluster runs do not depend on one machine's layout.
    """
    if path is None:
        path = os.environ.get("RETECO_QRELS_" + dataset.upper().replace("-", "_"))
    if path:
        text = str(path)
        if "::" in text:
            archive, member = text.split("::", 1)
            return read_qrels(archive, member)
        return read_qrels(text)
    key = dataset.lower()
    for name, (qpath, member) in QRELS.items():
        if name in key:
            return read_qrels(qpath, member)
    raise SystemExit(f"no qrels mapping for {dataset!r}; pass --qrels")


def dcg(grades) -> float:
    return sum(float(g) / math.log2(i + 2) for i, g in enumerate(grades))


def ndcg10(ranking, rel: dict[str, int]) -> float:
    gains = [rel.get(d, 0) for d in ranking[:10]]
    ideal = sorted(rel.values(), reverse=True)[:10]
    denom = dcg(ideal)
    return dcg(gains) / denom if denom else 0.0


def zscore(values) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=0)
    return (values - values.mean()) / (sd if sd else 1.0)


def order(scores) -> np.ndarray:
    return np.argsort(-np.asarray(scores, dtype=float), kind="stable")


def fused_ranking(row: dict) -> list[str]:
    """Equal-z fusion top-10 of the first-stage and reranker scores."""
    return [row["docs"][i] for i in order(zscore(row["dense"]) + zscore(row["bge"]))[:10]]


def mean_ci(values, draws: int = 4000, seed: int = 17) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
    }


def paired_ci(values, draws: int = 4000, seed: int = 17) -> dict:
    """Percentile paired-query bootstrap interval for a mean difference."""
    return mean_ci(values, draws=draws, seed=seed)


def bootstrap_p(values, draws: int = 4000, seed: int = 17) -> float:
    """Two-sided percentile bootstrap p-value, centred under the null."""
    values = np.asarray(values, dtype=float)
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(draws, len(values)))
    means = values[idx].mean(axis=1)
    centred = means - observed
    return float((np.sum(np.abs(centred) >= abs(observed)) + 1) / (draws + 1))


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, preserving the input labels."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        value = min(1.0, (m - rank) * p)
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def bh(pvalues: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values, preserving the input labels."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted = [0.0] * m
    running = 1.0
    for rank in range(m - 1, -1, -1):
        name, p = items[rank]
        value = min(1.0, p * m / (rank + 1))
        running = min(running, value)
        adjusted[rank] = running
    return {name: float(adjusted[i]) for i, (name, _) in enumerate(items)}
