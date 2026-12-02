"""Reconstruct incremental official consensus compute from archived inference, without qrels."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import tarfile

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from eval_evidence_reasoner import INSTRUCTION, verified
from score_specialist_shortlists import evidence


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived(path):
    with tarfile.open(path) as stream:
        return {m.name: json.load(stream.extractfile(m)) for m in stream if m.isfile()}


def identity(row):
    return row["domain"], row["qid"]


def main(args):
    from transformers import AutoTokenizer

    work, root = args.work, args.public
    cand_path = root / "reasoner_candidate_official_scores_20261126.tar.gz"
    judge_path = root / "evidence_reasoner_official_scores_20261126.tar.gz"
    cand, judge = archived(cand_path), archived(judge_path)
    small = cand["reasoner-dev-yuanbao.json"]
    pool = {identity(r): set(r["scores"]) for r in small["per_query"]}
    assert len(small["per_query"]) == len(pool) == 519 and all(len(v) == 60 for v in pool.values())
    big = [cand[f"reasoner-dev-8b-p{i}.json"] for i in range(3)]
    big_rows = [r for part in big for r in part["per_query"]]
    assert len(big_rows) == 519 and {identity(r): set(r["scores"]) for r in big_rows} == pool
    recovered = big[-1]["inference"]["recovered_sources"]
    sharded = [load(p) for p in sorted((work / "reasoner-dev-8b-p2-sharded").glob("*.json"))]
    expected = {identity(r): r["scores"] for r in big[-1]["per_query"]}
    cached = [r for p in sharded for r in p["scores"]]
    assert len(cached) == len({identity(r) for r in cached}) == 35
    assert all(expected[identity(r)] == r["scores"] for r in cached)
    assert sum(s["prompts"] for s in recovered) + 60 * len(cached) == 10380
    big_single = [p["inference"] for p in big[:2]] + recovered
    big_tokens = sum(p["tokens"] for p in big_single + sharded)
    logged = (work / "reasoner-dev-8b-p2-sharded.log").read_text(encoding="utf-8")
    last = re.findall(r"\w+ (\d+) / 173 queries (\d+)", logged)[-1]
    assert int(last[0]) == len(cached)
    sharded_min_seconds = float(last[1]) - 0.5
    big_min_device_seconds = sum(p["seconds"] for p in big_single) + 2 * sharded_min_seconds
    judge_source, groups = {}, defaultdict(list)
    shard_domains = []
    judge_traces = []
    for i in range(4):
        public = judge[f"scores-only-evidence-reasoner-dev-p{i}.json"]
        private = load(work / f"evidence-reasoner-dev-p{i}.json")
        assert public["inference"] == private["inference"] and private["instruction"] == INSTRUCTION
        assert len(private["per_query"]) == len(public["per_query"])
        counts = Counter()
        for a, b in zip(private["per_query"], public["per_query"], strict=True):
            key = identity(a)
            assert key == identity(b) and key not in judge_source
            obs = a["observations"]
            assert set(obs) == set(b["observations"]) and set(obs) <= pool[key] and len(obs) == 14
            assert all(
                {k: x[k] for k in ("direct", "reasoned", "verified")} == b["observations"][doc]
                for doc, x in obs.items()
            )
            judge_source[key] = obs
            counts[key[0]] += 14
        assert sum(counts.values()) == private["inference"]["pairs"]
        shard_domains.append(counts)
        judge_traces.append(private["inference"])
    manifest = load(work / "evidence-reasoner-dev.json")["queries"]
    assert len(manifest) == 519 and {identity(r) for r in manifest} == set(judge_source) == set(pool)
    for row in manifest:
        assert list(judge_source[identity(row)]) == row["docs"]
        groups[row["domain"]].append(row)
    tokenizer = AutoTokenizer.from_pretrained(work, local_files_only=True)
    per_domain = {}
    for domain, rows in sorted(groups.items()):
        bodies = read_documents(
            args.data / domain / "documents.jsonl", {doc for r in rows for doc in r["docs"]}
        )
        counts = Counter()
        for r in rows:
            obs = judge_source[identity(r)]
            vocab, query = terms(r["query"]), r["query"]
            views = defaultdict(list)
            for doc in r["docs"]:
                passage = evidence(bodies[doc], vocab, "dispersed")
                item = obs[doc]
                reply = item["response"]
                assert verified(reply, passage) == item["verified"]
                content = f"{INSTRUCTION}\n\nQuestion\n{query}\n\nDocument\n{passage}"
                prefix = tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                views["direct"].append(prefix + "Rating: ")
                views["generation_prefill"].append(prefix)
                views["rating_with_reply"].append(prefix + reply + "\nRating: ")
                views["decoded_reply_retokenized"].append(reply)
            for name, texts in views.items():
                counts[name] += sum(map(len, tokenizer(texts, add_special_tokens=False)["input_ids"]))
        per_domain[domain] = dict(counts)
    totals = {k: sum(v[k] for v in per_domain.values()) for k in next(iter(per_domain.values()))}
    judge_inputs = sum(totals[k] for k in ("direct", "generation_prefill", "rating_with_reply"))
    small_trace = small["inference"]
    judge_seconds = sum(p["seconds"] for p in judge_traces)
    small_seconds = small_trace["seconds"]
    total_seconds = small_seconds + big_min_device_seconds + judge_seconds
    return {
        "scope": "additional candidate judges and evidence generation above cached 0.39589 reference",
        "queries": 519,
        "domains": 13,
        "external_api_calls": 0,
        "public_archive_sha256": {p.name: sha(p) for p in (cand_path, judge_path)},
        "private_raw_archive_sha256": sha(work / "sources.tar.gz"),
        "tokenizer_sha256": {
            f: sha(work / f) for f in ("config.json", "tokenizer.json", "tokenizer_config.json")
        },
        "pointwise_yuanbao": small_trace,
        "pointwise_8b": {
            "pairs": 31140,
            "input_tokens": big_tokens,
            "one_gpu_portions": big_single,
            "two_gpu_completed_prompts": 60 * len(cached),
            "two_gpu_min_elapsed_seconds": sharded_min_seconds,
            "all_portions_device_seconds_lower_bound": big_min_device_seconds,
            "single_gpu_max_observed_mib": max(p["peak_mib"] for p in big_single),
        },
        "generation_4b": {
            "shards": judge_traces,
            "amortized_serial_device_seconds_per_query": judge_seconds / 519,
            "peak_allocated_mib": max(p["peak_mib"] for p in judge_traces),
            "batches_for_each_of_three_calls": sum(
                math.ceil(n / 8) for c in shard_domains for n in c.values()
            ),
            "token_counts": totals,
            "per_domain_tokens": per_domain,
        },
        "combined": {
            "logical_prompt_evaluations_per_query": 60 + 60 + 3 * 14,
            "nonpadding_input_tokens": small_trace["tokens"] + big_tokens + judge_inputs,
            "nonpadding_input_tokens_per_query": (small_trace["tokens"] + big_tokens + judge_inputs)
            / 519,
            "device_seconds_lower_bound": total_seconds,
            "device_seconds_lower_bound_per_query": total_seconds / 519,
            "allocated_gpu_hours_lower_bound_per_1000": total_seconds / 519 * 1000 / 3600,
            "serial_device_equivalent_throughput_upper_bound_qps": 519 / total_seconds,
        },
        "accounting": "Original successful shard clocks, excluding model startup before timers, upstream inference and failed work. "
        "Two-device interrupted shard has a last completed checkpoint clock rounded to seconds. "
        "Generation output IDs including EOS were not archived. Reply counts use decoded text retokenization. "
        "A logical prompt counts once per document and phase, independently of batching and decoding steps.",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--public", type=Path, default=Path("results/analysis"))
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    report = main(args)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["combined"], indent=2))
