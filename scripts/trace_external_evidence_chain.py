"""Follow annotated evidence through the same frozen retrieval stages for each question."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from check_head_release import fingerprint, label_bank
from confirm_reference_scale import load, write
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap


def support_roles(row):
    paragraphs = {p["idx"]: p for p in row["paragraphs"]}
    steps = row["question_decomposition"]
    documents = []
    parents = set()
    for position, step in enumerate(steps, 1):
        refs = {int(n) for n in re.findall(r"#(\d+)", step["question"])}
        if any(n >= position or n < 1 for n in refs):
            raise ValueError(f"Unexpected step dependency in {row['id']}")
        parents.update(refs)
        p = paragraphs[step["paragraph_support_idx"]]
        documents.append("wiki-" + fingerprint([p["title"], p["paragraph_text"]])[:24])
    bridges = {documents[i - 1] for i in parents}
    final = {doc for i, doc in enumerate(documents, 1) if i not in parents}
    return bridges, final


def grade(root, frozen, output):
    packet = load(frozen)
    assert packet["sha256"] == digest(packet["rows"])
    external = root / "data/external_evidence_20261129"
    selected = {r["qid"] for r in packet["rows"] if r["dataset"] == "musique"}
    roles = {}
    with (external / "musique-dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in selected:
                roles[row["id"]] = support_roles(row)
    assert set(roles) == selected
    datasets = {}
    for dataset in ("musique", "multihop_news"):
        rows = [r for r in packet["rows"] if r["dataset"] == dataset]
        gold = label_bank(rows, None, external, dataset)
        obs = defaultdict(list)
        counts = Counter()
        by_group = defaultdict(Counter)
        anomalies = []
        for r in rows:
            qid, group = r["qid"], r["domain"]
            relevant = gold[group, qid]
            pool = r["pool"]
            current = set(r["current"])
            assert relevant and len(set(pool)) == len(pool) == 100
            ranks = dict(pool=pool, dense=pool[:10], fused=r["current"],
                         shallow=r["shallow"], local=r["local"], scalar=r["fitted"])
            if relevant <= current:
                cause = "complete_in_head"
            elif relevant <= set(pool):
                cause = "all_available_but_incomplete_in_head"
            else:
                cause = "missing_from_pool"
            counts[cause] += 1
            by_group[group][cause] += 1
            roles_match = False
            if dataset == "musique":
                bridges, final = roles[qid]
                roles_match = bool(bridges and final and bridges | final == relevant)
                if roles_match:
                    counts["roles_overlap"] += int(bool(bridges & final))
                else:
                    anomalies.append(qid)
            for name, seq in ranks.items():
                present = set(seq)
                assert len(seq) == len(present) and present <= set(pool)
                complete = int(relevant <= present)
                def record(metric, value):
                    obs[name + "/" + metric].append((group, qid + "_single", value))
                record("all", complete)
                record("recall", len(relevant & present) / len(relevant))
                counts[name + "/complete"] += complete
                if name in ("shallow", "local", "scalar"):
                    change = complete - int(relevant <= current)
                    counts[name + "/gain"] += int(change > 0)
                    counts[name + "/loss"] += int(change < 0)
                    record("all_minus_fused", change)
                if roles_match:
                    bridge_hits, final_hits = len(bridges & present), len(final & present)
                    br, fr = bridge_hits / len(bridges), final_hits / len(final)
                    record("bridge_recall", br)
                    record("final_recall", fr)
                    record("bridge_minus_final", br - fr)
                    if name == "fused":
                        pool_set = set(pool)
                        bridge_loss = len(bridges & pool_set)/len(bridges) - br
                        final_loss = len(final & pool_set)/len(final) - fr
                        record("bridge_loss_from_pool", bridge_loss)
                        record("final_loss_from_pool", final_loss)
                        record("extra_final_loss_from_pool", final_loss - bridge_loss)
                    role = ("both" if final_hits else "bridge_only") if bridge_hits else (
                        "final_only" if final_hits else "neither")
                    by_group[group][name + "/" + role] += 1
        assert sum(counts[k] for k in ("complete_in_head", "all_available_but_incomplete_in_head",
                                       "missing_from_pool")) == len(rows)
        datasets[dataset] = dict(n=len(rows), counts=counts, by_group=by_group,
                                 role_schema_mismatch=anomalies,
                                 metrics={k: bootstrap(v) for k, v in obs.items()})
        print(dataset, len(rows), {k: counts[k] for k in (
            "complete_in_head", "all_available_but_incomplete_in_head", "missing_from_pool")},
            "role_schema_mismatches", len(anomalies))
    write(output, dict(prediction_sha256=packet["sha256"], datasets=datasets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "frozen", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    grade(args.root, args.frozen, args.output)
