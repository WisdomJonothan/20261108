"""Write the maintained 14-document consensus head as per-domain TREC runs, using inference inputs only."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile

from audit_official_consensus_compute import archived, identity, load
from build_temporal_confirmation import locked_consensus
from eval_evidence_reasoner import select_evidence_pool
from lib_reteco import write_trec_run


def archived_dev(root):
    candidate = archived(root / "reasoner_candidate_official_scores_20261126.tar.gz")
    grades = archived(root / "evidence_reasoner_official_scores_20261126.tar.gz")
    reference = load(root / "evidence_document_repair_20261125.json")
    if reference["selected"] != "restore_0":
        raise ValueError("Archived reference policy differs")
    current = {identity(r): r["rankings"]["restore_0"] for r in reference["dev_per_query"]}
    small = {identity(r): r["scores"] for r in candidate["reasoner-dev-yuanbao.json"]["per_query"]}
    large = {
        identity(r): r["scores"]
        for i in range(3)
        for r in candidate[f"reasoner-dev-8b-p{i}.json"]["per_query"]
    }
    obs = {identity(r): r["observations"] for part in grades.values() for r in part["per_query"]}
    if (
        len(current) != 519
        or current.keys() != small.keys()
        or current.keys() != large.keys()
        or current.keys() != obs.keys()
    ):
        raise ValueError("Incomplete official dev score archives")
    # The archival scorer inserts keys in candidate order. Verify all 519 lists against the original manifest.
    ordered = sorted([[d, q, list(s)] for (d, q), s in small.items()])
    raw = json.dumps(ordered, separators=(",", ":"), ensure_ascii=True).encode()
    if (
        hashlib.sha256(raw).hexdigest()
        != "9c904608b323ac2a7acba975e465003a06961b822953e1e282f2e6f899de60d9"
    ):
        raise ValueError("Released archive no longer reproduces the ordered 60-document manifest")
    return [
        {
            "domain": d,
            "qid": q,
            "docs": docs,
            "reference": current[d, q],
            "pointwise_8b": large[d, q],
            "yuanbao": small[d, q],
            "observations": obs[d, q],
        }
        for d, q, docs in ordered
    ]


def predict(row):
    docs, current = row["docs"], row["reference"]
    large, small, obs = row["pointwise_8b"], row["yuanbao"], row["observations"]
    if (
        len(docs) != 60
        or len(set(docs)) != 60
        or len(current) != 10
        or len(set(current)) != 10
        or not set(current) <= set(docs)
    ):
        raise ValueError("Expected ordered sixty distinct candidates and their ten-document reference")
    if (
        set(docs) != large.keys()
        or set(docs) != small.keys()
        or not all(math.isfinite(v) for scores in (large, small) for v in scores.values())
    ):
        raise ValueError("The 8B and Yuanbao pointwise scores must cover all sixty candidates")
    pool = select_evidence_pool(docs, current, (large, small), 2)
    if len(set(pool)) != 14 or set(pool) != obs.keys():
        raise ValueError("Evidence grades do not cover the computed fourteen-document pool")
    for d in pool:
        item = obs[d]
        if not isinstance(item["verified"], bool):
            raise ValueError("Expected boolean quote verification")
        need = ("reasoned",) if item["verified"] else ("reasoned", "direct")
        if not all(math.isfinite(item[k]) and 0 <= item[k] <= 3.000001 for k in need):
            raise ValueError("Expected finite ordinal expected grades")
    *_, result = locked_consensus(docs, large, current, pool, obs)
    return result


def export(rows, destination):
    runs = defaultdict(dict)
    for row in rows:
        d, q = identity(row)
        if not d.isascii() or not d.isalnum() or not q or any(c.isspace() for c in q):
            raise ValueError("Invalid TREC domain or query identifier")
        if q in runs[d] or any(not s or any(c.isspace() for c in s) for s in row["docs"]):
            raise ValueError("Duplicate query or invalid document identifier")
        top = predict(row)
        runs[d][q] = [(doc, 10 - rank) for rank, doc in enumerate(top)]
    if not runs or destination.exists():
        raise ValueError("Use nonempty inputs and a fresh output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        ready = Path(tmp) / "runs"
        for d, ranked in sorted(runs.items()):
            write_trec_run(ready / f"{d}.trec", ranked, tag="reteco-consensus")
        ready.rename(destination)
    print(f"Wrote {sum(map(len,runs.values()))} queries in {len(runs)} domains")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archived-dev", type=Path, metavar="ANALYSIS_DIRECTORY")
    source.add_argument("--inputs", type=Path, help="JSONL, one inference record per query")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.inputs:
        with a.inputs.open(encoding="utf-8") as f:
            export((json.loads(line) for line in f if line.strip()), a.out)
    else:
        export(archived_dev(a.archived_dev), a.out)
