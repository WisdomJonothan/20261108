"""Evaluate protected, two-direction pseudo-feedback in the complete native index."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap


def unit(x):
    scale = np.linalg.norm(x)
    if scale < 1e-9:
        raise ValueError("Degenerate search direction")
    return x / scale


def build_probes(row, query, anchors):
    q = unit(query)
    anchors = np.array([unit(x) for x in anchors])
    i, j = min(combinations(range(5), 2), key=lambda ij: np.dot(anchors[ij[0]], anchors[ij[1]]))
    seed = hashlib.sha256((row["domain"] + "/" + row["qid"]).encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "big"))
    vectors = []
    for direction in (anchors[i] - anchors[j], anchors.mean(axis=0), rng.normal(size=q.shape)):
        axis = unit(direction - q * np.dot(q, direction))
        vectors.extend([q + 0.25 * axis, q - 0.25 * axis])
    return vectors


def search(corpus, probes, depth=100):
    # Corpus positions break all score ties. Merge the exact top hits per block.
    queries = np.asarray(probes, dtype=np.float32)
    scores = np.empty((len(queries), 0), np.float32)
    idx = np.empty((len(queries), 0), np.int64)
    for start in range(0, len(corpus), 8192):
        block = queries @ corpus[start:start + 8192].T
        order = np.argsort(-block, axis=1, kind="stable")[:, :depth]
        scores = np.concatenate([scores, np.take_along_axis(block, order, axis=1)], axis=1)
        idx = np.concatenate([idx, order + start], axis=1)
        keep = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
        idx = np.take_along_axis(idx, keep, axis=1)
        scores = np.take_along_axis(scores, keep, axis=1)
    return idx


def predict(root, work, frozen):
    base = root / "experiments/query-data-coverage-20261130"
    rows = load(work / "inputs.private.json.gz")["rows"]
    queries = load(base / "merged-vectors/summary.json")["queries"]
    ix = {(r["domain"], r["qid"]): i for i, r in enumerate(queries) if r["dataset"] == "reteco"}
    vectors = np.load(base / "seed431/vectors-large_e8.npy", mmap_mode="r")
    domains = defaultdict(list)
    for row in rows:
        if row["size"] in (242, 191):
            domains[row["domain"]].append(row)
    result, profiles = [], {}
    for domain, group in sorted(domains.items()):
        started = perf_counter()
        with (root / "data/track1_tempo" / domain / "documents.jsonl").open(encoding="utf8") as f:
            ids = [json.loads(line)["id"] for line in f]
        lookup = {name: i for i, name in enumerate(ids)}
        corpus = np.load(root / "emb" / f"doc_emb_mxbai_{len(ids)}.npy", mmap_mode="r")
        probes = []
        for r in group:
            q = vectors[ix[domain, r["qid"]]].astype(float)
            head = [lookup[k] for k in r["top100"]]
            assert np.max(np.diff(corpus[head].astype(float) @ q)) < 0.0001
            probes.extend(build_probes(r, q, corpus[head[:5]].astype(float)))
        begin_scan = perf_counter()
        ranks = search(corpus, probes).reshape(len(group), 6, 100)
        scan_seconds = perf_counter() - begin_scan
        for r, responses in zip(group, ranks, strict=True):
            base_ranks = r["top100"]
            arms = {"base": base_ranks}
            for name, branches in (("disagreement", (0, 1)), ("centroid", (2, 3)),
                                   ("random", (4, 5)), ("one_centroid", (2,))):
                additions = (ids[i] for i in responses[list(branches)].T.flat)
                pool = list(dict.fromkeys([*base_ranks[:80], *additions]))[:100]
                assert len(pool) == 100 and pool[:80] == base_ranks[:80]
                arms[name] = pool
            result.append({k: r[k] for k in ("domain", "qid", "size")} | {"pools": arms})
        profiles[domain] = dict(n=len(group), corpus=len(ids), scan_seconds=scan_seconds,
                                 elapsed_seconds=perf_counter()-started)
        print(domain, profiles[domain], flush=True)
    assert len(result) == 433
    save(frozen, dict(rows=result, sha256=digest(result), profiles=profiles))


def grade(root, frozen, output):
    p = load(frozen)
    assert p["sha256"] == digest(p["rows"])
    gold = label_bank(p["rows"], root / "data/track1_tempo", None, "reteco")
    groups = defaultdict(lambda: defaultdict(list))
    for r in p["rows"]:
        d, q = r["domain"], r["qid"]
        relevant = gold[d, q]
        assert relevant
        hits = {k: set(pool) & relevant for k, pool in r["pools"].items()}
        for k, found in hits.items():
            values = dict(recall=len(found)/len(relevant), all_gold=int(found==relevant),
                          gained=int(bool(found-hits["base"])), lost=int(bool(hits["base"]-found)),
                          disagreement_advantage=(len(hits["disagreement"])-len(found))/len(relevant))
            for m, value in values.items():
                groups[r["size"]][k+"/"+m].append((d, q, value))
    panels = {n: {k: bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    passed = all(m[k+"/disagreement_advantage"]["point"] > 0 for m in panels.values()
                 for k in ("base", "centroid", "random"))
    passed &= max(m["base/disagreement_advantage"]["point"] for m in panels.values()) >= .005
    save(output, dict(panels=panels, eligible=passed, sha256=p["sha256"], profiles=p["profiles"]))
    for n,m in panels.items():
        print(n, {k: v["point"] for k,v in m.items() if k.endswith("/recall")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["predict", "grade"])
    for name in ("root", "work", "frozen", "output"):
        parser.add_argument("--"+name, type=Path, required=name in ("root", "frozen"))
    a = parser.parse_args()
    with threadpool_limits(limits=3):
        if a.stage == "predict":
            predict(a.root, a.work, a.frozen)
        else:
            grade(a.root, a.frozen, a.output)
