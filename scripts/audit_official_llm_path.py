"""Reconstruct upstream prompt costs and test conditional direct grading on frozen decisions."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
from transformers import AutoTokenizer

from audit_official_consensus_compute import archived, identity, load, sha
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import passages, prompt, strip_html, terms
from eval_evidence_reasoner import INSTRUCTION, verified
from replay_anchor_edit_scope import z
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from score_specialist_shortlists import PREFIX, SUFFIX, TEMPORAL_INSTRUCT, evidence


def reference_cost(root, expected):
    result, pools = {}, {}
    for view in ("temporal", "dispersed"):
        path = root / f"rerank_headroom_{view}_scores_20261125.tar.gz"
        parts = archived(path).values()
        rows = [r for p in parts for r in p["per_query"]]
        assert len(rows) == 519 and {identity(r) for r in rows} == expected
        assert all(len(r["scores"]) == 30 for r in rows)
        for row in rows:
            key = identity(row)
            docs = set(row["scores"])
            assert key not in pools or pools[key] == docs
            pools[key] = docs
        traces = [p["inference"] for p in parts]
        result[view] = {
            "prompts": sum(t["prompts"] for t in traces),
            "tokens": sum(t["tokens"] for t in traces),
            "seconds": sum(t["seconds"] for t in traces),
            "peak_mib": max(t["peak_mib"] for t in traces),
            "archive_sha256": sha(path),
        }
        assert result[view]["prompts"] == 519 * 30 and all(t["resumed_domains"] == 0 for t in traces)
    return result, pools


def audit(args):
    work, root = args.work, args.public
    stage = load(args.stage)
    assert sha(work / "sources.tar.gz") == stage["private_raw_archive_sha256"]
    manifests = load(work / "evidence-reasoner-dev.json")["queries"]
    route = load(root.parent / "replacement_v2" / "expanded3_fixed_dev.json")
    route_rows = {identity(r): r["actions"] for r in route["budgets"]["18"]["per_query"]}
    points = {
        identity(r): r["rankings"]["pretrained/adaptive30_free"]
        for r in load(root / "qwen_8b_wide_official_dev_20261126.json")["per_query"]
    }
    targets = load(root / "evidence_consensus_head_official_dev_20261126.json")
    assert targets["selected"] == "verified_0.5"
    ranks = {identity(r): r["rankings"] for r in targets["per_query"]}
    reasoners = {
        identity(r): r["observations"]
        for i in range(4)
        for r in load(work / f"evidence-reasoner-dev-p{i}.json")["per_query"]
    }
    keys = {identity(r) for r in manifests}
    assert (
        len(keys) == 519
        and keys == route_rows.keys() == points.keys() == ranks.keys() == reasoners.keys()
    )
    previous, narrow = reference_cost(root, keys)
    wide_archive = archived(root / "reasoner_candidate_official_scores_20261126.tar.gz")
    wide = {
        identity(r): set(r["scores"]) for r in wide_archive["reasoner-dev-yuanbao.json"]["per_query"]
    }
    point_dir = work / "pointwise-tokenizer"
    anchor_by_query = {identity(r): r["inference"] for r in load(point_dir / "anchor-cost-519.json")}
    assert keys == anchor_by_query.keys() == wide.keys()
    point_tokenizer = AutoTokenizer.from_pretrained(point_dir, local_files_only=True)
    yuanbao_dir = work / "yuanbao-tokenizer"
    yuanbao_tokenizer = AutoTokenizer.from_pretrained(yuanbao_dir, local_files_only=True)
    yuanbao_wrapper = sum(
        len(yuanbao_tokenizer.encode(x, add_special_tokens=False)) for x in (PREFIX, SUFFIX)
    )
    wrapper_size = sum(
        len(point_tokenizer.encode(x, add_special_tokens=False)) for x in (PREFIX, SUFFIX)
    )
    costs_by_query = []
    anchor = load(root / "anchor_reranker_qwen8b_dev100_20261125.json")
    assert keys == {identity(r) for r in anchor["per_query"]}
    assert anchor["inference"]["prompts"] == 198 * 519
    tokenizer = AutoTokenizer.from_pretrained(work, local_files_only=True)
    counts = Counter()
    by_domain = defaultdict(list)
    for r in manifests:
        by_domain[r["domain"]].append(r)
    for domain, rows in sorted(by_domain.items()):
        wanted = {doc for r in rows for doc in wide[identity(r)] | set(r["docs"])}
        for r in rows:
            for action in route_rows[identity(r)]:
                wanted.update((action["incumbent"], action["challenger"]))
        corpus = read_documents(args.data / domain / "documents.jsonl", wanted)
        queries = {
            r["id"]: strip_html(r["query"])
            for line in (args.data / domain / "examples_dev.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
            for r in [json.loads(line)]
        }
        for r in rows:
            key, docs = identity(r), r["docs"]
            q = queries[r["qid"]]
            actions = sorted(route_rows[key], key=lambda a: (a["slot"], -a["prior"]))
            assert len(actions) == 18
            vocab = terms(q)
            passages_by_doc = {
                d: passages(corpus[d], vocab)[0]
                for a in actions
                for d in (a["incumbent"], a["challenger"])
                if d in corpus
            }
            prompts = []
            for a in actions:
                pair = {s + "_text": passages_by_doc[a[s]] for s in ("incumbent", "challenger")}
                for reverse in (False, True):
                    message = prompt({"query": q}, pair, False, reverse)
                    prompts.append(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": message}],
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
            lens = list(map(len, tokenizer(prompts, add_special_tokens=False)["input_ids"]))
            counts["external18_input_tokens"] += sum(lens)
            counts["external6_input_tokens"] += sum(lens[:12])
            observations, available, omitted = reasoners[key], {}, []
            full_query = r["query"]
            vocab = terms(full_query)
            views = {"direct": [], "generation_prefill": [], "rating_with_reply": []}
            for doc in docs:
                item = observations[doc]
                passage = evidence(corpus[doc], vocab, "dispersed")
                keep_direct = not verified(item["response"], passage)
                assert keep_direct == (not item["verified"])
                available[doc] = {k: item[k] for k in ("verified", "reasoned")}
                content = f"{INSTRUCTION}\n\nQuestion\n{full_query}\n\nDocument\n{passage}"
                prefix = tokenizer.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                direct = prefix + "Rating: "
                views["direct"].append(direct)
                views["generation_prefill"].append(prefix)
                views["rating_with_reply"].append(prefix + item["response"] + "\nRating: ")
                if keep_direct:
                    available[doc]["direct"] = item["direct"]
                else:
                    omitted.append(direct)
            saved = (
                sum(map(len, tokenizer(omitted, add_special_tokens=False)["input_ids"]))
                if omitted
                else 0
            )
            counts["skipped_direct_calls"] += len(omitted)
            counts["skipped_direct_input_tokens"] += saved
            tokens = {
                name: sum(map(len, tokenizer(texts, add_special_tokens=False)["input_ids"]))
                for name, texts in views.items()
            }
            for mode, candidates in (("temporal", narrow[key]), ("dispersed", wide[key])):
                ids = sorted(candidates)
                texts = [
                    f"<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {full_query}\n<Document>: "
                    + evidence(corpus[d], vocab, mode)
                    for d in ids
                ]
                lengths = [
                    wrapper_size + len(v)
                    for v in point_tokenizer(texts, add_special_tokens=False)["input_ids"]
                ]
                assert max(lengths) <= 4096 and narrow[key] <= wide[key]
                if mode == "temporal":
                    tokens["reference_single_excerpt"] = sum(lengths)
                else:
                    tokens["reference_two_excerpt"] = sum(
                        v for d, v in zip(ids, lengths, strict=True) if d in narrow[key]
                    )
                    tokens["pointwise_8b"] = sum(lengths)
                    yuanbao_lengths = [
                        yuanbao_wrapper + len(v)
                        for v in yuanbao_tokenizer(texts, add_special_tokens=False)["input_ids"]
                    ]
                    assert max(yuanbao_lengths) <= 4096
                    tokens["pointwise_yuanbao"] = sum(yuanbao_lengths)
            anchor_time = anchor_by_query[key]
            assert anchor_time["prompts"] == 198
            tokens.update(anchor=anchor_time["prompt_tokens"], six_pairs=sum(lens[:12]))
            costs_by_query.append(
                {
                    "domain": key[0],
                    "qid": key[1],
                    "logical_calls": 432,
                    "conditional_logical_calls": 432 - len(omitted),
                    "input_tokens": sum(tokens.values()),
                    "conditional_input_tokens": sum(tokens.values()) - saved,
                    "tokens_by_stage": tokens,
                    "anchor_seconds": anchor_time["seconds"],
                    "anchor_batches": anchor_time["batches"],
                }
            )
            prior = z(1 / np.log2(2 + np.arange(len(docs))))

            def vote(grades):
                ordering = np.argsort(-(0.5 * prior + 0.5 * z(grades)), kind="stable")
                return [docs[i] for i in ordering[:10]]

            reasoned = vote([available[d]["reasoned"] for d in docs])
            checked = vote(
                [
                    available[d]["reasoned"] if available[d]["verified"] else available[d]["direct"]
                    for d in docs
                ]
            )
            consensus = reciprocal((docs[:10], reasoned, checked, points[key]), 60)
            final = head(consensus, points[key], available, True, 0.5)
            assert consensus == ranks[key]["candidate"] and final == ranks[key]["verified_0.5"]
            counts["identical_full_top_tens"] += 1
    assert counts["identical_full_top_tens"] == 519
    a = anchor["inference"]
    extra = stage["combined"]
    previous_tokens = sum(t["tokens"] for t in previous.values())
    previous_seconds = sum(t["seconds"] for t in previous.values())
    route_tokens = counts["external6_input_tokens"]
    deployed_tokens = (
        route_tokens + a["prompt_tokens"] + previous_tokens + extra["nonpadding_input_tokens"]
    )
    archived_tokens = deployed_tokens - route_tokens + counts["external18_input_tokens"]
    archived_seconds = (
        extra["device_seconds_lower_bound"] + previous_seconds + a["seconds"] + route["seconds"]
    )
    assert sum(r["input_tokens"] for r in costs_by_query) == deployed_tokens
    expected_tokens = {
        **{
            k: v
            for k, v in stage["generation_4b"]["token_counts"].items()
            if k != "decoded_reply_retokenized"
        },
        "pointwise_8b": stage["pointwise_8b"]["input_tokens"],
        "pointwise_yuanbao": stage["pointwise_yuanbao"]["tokens"],
        "reference_single_excerpt": previous["temporal"]["tokens"],
        "reference_two_excerpt": previous["dispersed"]["tokens"],
        "six_pairs": route_tokens,
        "anchor": a["prompt_tokens"],
    }
    assert all(
        sum(r["tokens_by_stage"][k] for r in costs_by_query) == v for k, v in expected_tokens.items()
    )
    assert abs(sum(r["anchor_seconds"] for r in costs_by_query) - a["seconds"]) < 1e-7
    return {
        "queries": len(keys),
        "pointwise_tokenizer_sha256": sha(point_dir / "tokenizer.json"),
        "yuanbao_tokenizer_sha256": sha(yuanbao_dir / "tokenizer.json"),
        "pointwise_model_revisions": {
            "8b": "77d193c791ed757ca307ee72715aa132723da912",
            "yuanbao": "0101299a7937a016848d8d55b092f6e31cfa312d",
        },
        "anchor_per_query_cost_sha256": sha(point_dir / "anchor-cost-519.json"),
        "per_query": costs_by_query,
        "scope": "LLM stages of released official dev rankings, conditioned on dense indices and frozen CE scores",
        "matched_4b_reference_repair": previous,
        "anchor_8b": a,
        "source_files_sha256": {
            p.name: sha(p)
            for p in [
                root.parent / "replacement_v2" / "expanded3_fixed_dev.json",
                root / "anchor_reranker_qwen8b_dev100_20261125.json",
                args.stage,
            ]
        },
        "external18_cache": {
            k: route[k] for k in ("prompts", "seconds", "gpu_peak_mb", "ce_tag", "start_tag")
        },
        "cross_checks": dict(counts),
        "released_policy": {
            "llm_logical_calls_per_query": 12 + 198 + 60 + 162,
            "llm_input_tokens_per_query": deployed_tokens / 519,
            "llm_input_tokens": deployed_tokens,
            "conditional_direct_input_tokens_per_query": (
                deployed_tokens - counts["skipped_direct_input_tokens"]
            )
            / 519,
            "conditional_direct_logical_calls_per_query": 432 - counts["skipped_direct_calls"] / 519,
        },
        "archived_full_score_banks": {
            "llm_logical_calls_per_query": 36 + 198 + 60 + 162,
            "llm_input_tokens_per_query": archived_tokens / 519,
            "llm_input_tokens": archived_tokens,
            "device_seconds_lower_bound": archived_seconds,
            "device_seconds_lower_bound_per_query": archived_seconds / 519,
            "device_equivalent_throughput_upper_bound_qps": 519 / archived_seconds,
            "gpu_hours_lower_bound_per_1000_queries": archived_seconds / 519 / 3.6,
            "max_observed_single_device_allocated_mib": max(
                a["gpu_peak_mb"],
                route["gpu_peak_mb"],
                stage["pointwise_8b"]["single_gpu_max_observed_mib"],
                stage["generation_4b"]["peak_allocated_mib"],
                stage["pointwise_yuanbao"]["peak_mib"],
                *(r["peak_mib"] for r in previous.values()),
            ),
        },
        "excluded": "Dense query and corpus encoders, two CE score features, index access and CPU policies. "
        "The 18-action cache is timed as executed; the six-action deployment has no independent service latency trace. "
        "Recovered stages and concurrent devices are counted in allocated device-seconds. "
        "Conditional grading replays actual scores with verified direct scores removed; fresh batch timing is unmeasured.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--public", type=Path, default=Path("results/analysis"))
    p.add_argument(
        "--stage", type=Path, default=Path("results/analysis/official_consensus_compute_20261203.json")
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = audit(a)
    a.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: out[k] for k in ("cross_checks", "released_policy", "archived_full_score_banks")},
            indent=2,
        )
    )
