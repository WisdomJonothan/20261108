"""Audit frozen transfer ranks, support reuse, article sensitivity and measured cost."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import numpy as np
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from fit_conditional_step_nominations import save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_scalar_or_local_exchange import from_full_matrix
from test_support_anchors import bootstrap
from trace_external_evidence_chain import support_roles


def check_scalar_family(pool, dense, ce, edited):
    """Exhaust all line crossings, including tie points and open intervals."""
    i, j = np.triu_indices(len(pool), 1)
    diff = ce[j] - ce[i]
    separated = diff != 0
    crossing = (dense[i[separated]] - dense[j[separated]]) / diff[separated]
    knots = np.unique(np.r_[0., crossing[crossing >= 0]])
    probes = np.r_[knots, (knots[1:] + knots[:-1])/2, knots[-1] + max(1., knots[-1])]
    target = np.array([pool.index(d) for d in edited])
    found_set = found_order = False
    for offset in range(0, len(probes), 256):
        alphas = probes[offset:offset+256, None]
        head = np.argsort(-(dense[None, :] + alphas*ce[None, :]), axis=1, kind="stable")[:, :10]
        found_order |= bool((head == target).all(axis=1).any())
        found_set |= bool((np.sort(head,axis=1) == np.sort(target)).all(axis=1).any())
    return found_set, found_order


def measure_cost(pred):
    n = len(pred["rows"])
    ce = pred["upstream_ce"]
    enc = pred["encoder"]["adapted"]
    logical = {
        arm: {k: mean(r["costs"][arm][k] for r in pred["rows"]) for k in ("windows", "tokens")}
        for arm in ("shallow", "relevance")
    }
    active = ce["scoring_seconds"] + enc["seconds"]
    # Include per-query preparation, CPU index search, and both nomination rules.
    warm = active + ce["preparation_seconds"] + pred["search_seconds"] + pred["rank_seconds"]
    return dict(
        queries=n, hardware=ce["gpu"],
        model_inputs_per_query=(ce["model_inputs"] + enc["model_inputs"]) / n,
        forwards_per_query=(ce["forward_batches"] + enc["forward_batches"]) / n,
        input_tokens_per_query=(ce["input_tokens"] + enc["input_tokens"]) / n,
        padded_tokens_per_query=(ce["padded_tokens"] + enc["padded_tokens"]) / n,
        generated_tokens=ce["generated_tokens"] + enc["generated_tokens"], paid_api_calls=0,
        peak_allocated_mib=max(ce["peak_allocated_mib"], enc["peak_allocated_mib"]),
        peak_reserved_mib=max(ce["peak_reserved_mib"], enc["peak_reserved_mib"]),
        active_seconds_per_query=active / n, warm_seconds_per_query=warm / n,
        warm_queries_per_second=n / warm, device_hours_per_1000_queries=active / n / 3.6,
        warm_device_reservation_hours_per_1000_queries=warm / n / 3.6, logical_seven=logical,
        initial_encoder_load_s=pred["encoder_setup_seconds"], accumulated_ce_model_load_s=ce["loading_seconds"])


def historical_roles(external, rows):
    # Match the two hop strata of the reserved study; previous scores were already observed.
    wanted = {r["qid"]: r for r in rows if r["dataset"] == "musique" and r["domain"] in ("2-hop", "3-hop")}
    obs = defaultdict(list)
    mismatch = []
    with (external / "musique-dev.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            source = json.loads(line)
            qid = source["id"]
            if qid not in wanted:
                continue
            r = wanted[qid]
            bridges, final = support_roles(source)
            relevant = {p["idx"] for p in source["paragraphs"] if p["is_supporting"]}
            if not bridges or not final or {s["paragraph_support_idx"] for s in source["question_decomposition"]} != relevant:
                mismatch.append(qid)
                continue
            head = set(r["rankings"]["current"])
            br = len(bridges & head) / len(bridges)
            fr = len(final & head) / len(final)
            for key, v in (("bridge", br), ("final", fr), ("bridge_minus_final", br-fr)):
                obs[key].append((r["domain"], qid+"_single", v))
    assert len(obs["bridge"]) + len(mismatch) == len(wanted)
    return dict(n=len(wanted), mismatch=mismatch, **{k:bootstrap(v) for k,v in obs.items()})


def audit(root, repo, work):
    frozen = load(work / "scalar-predictions.json.gz")
    assert frozen["sha256"] == digest(frozen["rows"])
    prior = load(repo / "results/analysis/ordinary_nomination_transfer_predictions_20261201.json.gz")
    reservation = load(work / "reservation.json")
    primary = load(repo / "results/analysis/ordinary_nomination_fresh_20261201.json.gz")
    result = {}
    for ds in ("musique", "multihop_news"):
        pred = load(work / ds / "predictions.json.gz")
        rows = [r for r in frozen["rows"] if r["dataset"] == ds]
        prior_rows = [r for r in prior["rows"] if r["dataset"] == ds]
        ids = [r["qid"] for r in rows]
        assert ids == reservation["datasets"][ds]["qids"] == [r["qid"] for r in pred["rows"]]
        assert len(set(ids)) == len(ids) and set(ids).isdisjoint(r["qid"] for r in prior_rows)
        assert pred["sha256"] == digest(pred["rows"])
        bank = load(work / ds / "ce.private.json.gz")["rows"]
        search = from_full_matrix(root / "experiments/query-data-coverage-20261130", work / ds, ds, bank, pred["rows"])
        confirm_edits = 0
        for r, (_, _, pool, d, c) in zip(rows, search, strict=True):
            assert pool == r["pool"]
            if r["local"] != r["current"]:
                assert check_scalar_family(pool, d, c, r["local"]) == (r["any_set"] is not None, r["any_order"] is not None)
                confirm_edits += 1
        gold = label_bank(rows + prior_rows, None, root / "data/external_evidence_20261129", ds)
        corpus_path = root / "experiments/query-data-coverage-20261130/confirmation" / ds / "data/track1_tempo" / ds / "documents.jsonl"
        with corpus_path.open(encoding="utf8") as stream:
            corpus_ids = {json.loads(line)["id"] for line in stream}
        prior_docs = set().union(*(gold[r["domain"], r["qid"]] for r in prior_rows))
        supports = Counter()
        shared_counts = Counter()
        completion = Counter()
        observations = []
        changed = defaultdict(Counter)
        for r, p in zip(rows, pred["rows"], strict=True):
            group, qid = r["domain"], r["qid"]
            relevant = gold[group, qid]
            assert relevant and p["ranks"]["relevance/median"] == r["local"]
            assert p["ranks"]["shallow/median"] == r["shallow"]
            supports.update(relevant)
            shared_counts["gold_missing_from_index"] += int(not relevant <= corpus_ids)
            shared = relevant & prior_docs
            shared_counts["any_prior_gold"] += int(bool(shared))
            shared_counts["all_prior_gold"] += int(shared == relevant)
            missing = relevant - set(r["current"])
            if not missing:
                cause = "already_complete"
            elif not relevant <= set(r["pool"]):
                cause = "absent_from_pool"
            elif len(missing) > 1:
                cause = "multiple_swaps_needed"
            elif all(doc in relevant for doc in r["current"][7:]):
                cause = "tail_occupied_by_support"
            elif missing.isdisjoint(r["offers"]["relevance"]):
                cause = "missing_from_offer"
            elif r["choices"]["relevance"]["entrant"] not in missing:
                cause = "different_entrant_chosen"
            elif r["current"][r["choices"]["relevance"]["pos"]] in relevant:
                cause = "would_evict_support"
            elif relevant <= set(r["local"]):
                cause = "completed"
            else:
                assert not r["choices"]["relevance"]["gate"]["median"]
                cause = "gate_declined"
            completion[cause] += 1
            values = {a: ndcg_at_k(r[a], relevant, 10) for a in ("local", "shallow", "current", "fitted")}
            changed[group]["n"] += 1
            changed[group]["changed_score"] += int(values["local"] != values["shallow"])
            changed[group]["changed_ranks"] += int(r["local"] != r["shallow"])
            observations.append((group, relevant, {a: values["local"]-values[a] for a in ("shallow","current","fitted")}))
        def macro(arm, exclude=None):
            groups = defaultdict(list)
            for group, refs, metrics in observations:
                if exclude not in refs:
                    groups[group].append(metrics[arm])
            assert len(groups) == len({r["domain"] for r in rows})
            return mean(mean(v) for v in groups.values())
        sensitivity = {}
        for arm in ("shallow", "current", "fitted"):
            changes = [macro(arm, doc) for doc in supports]
            sensitivity[arm] = dict(point=macro(arm), min=min(changes), max=max(changes))
        assert abs(sensitivity["shallow"]["point"] - primary["datasets"][ds]["metrics"]["relevance_minus_shallow/median"]["point"]) < 1e-12
        frequency = {}
        for group, counts in changed.items():
            ci = binomtest(counts["changed_score"], counts["n"]).proportion_ci(method="exact")
            frequency[group] = dict(counts, changed_score_frequency_ci95=[ci.low, ci.high])
        result[ds] = dict(indexed_documents=len(corpus_ids), prior_queries=len(prior_rows), fresh_queries=len(rows), shared_gold_counts=shared_counts,
                          unique_fresh_gold=len(supports), maximum_queries_sharing_gold=max(supports.values()),
                          leave_one_gold_doc_out=sensitivity, changed_vs_shallow=frequency,
                          scalar_curve_edits_verified=confirm_edits, completion_partition=completion,
                          cost=measure_cost(pred))
    return dict(prediction_sha256=frozen["sha256"], datasets=result,
                previous_musique_roles=historical_roles(root/"data/external_evidence_20261129", prior["rows"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "work", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        save(args.output, audit(args.root, Path(__file__).resolve().parents[1], args.work))
