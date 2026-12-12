"""Cross frozen query masks and candidate choices under the original edit quotas."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from conditional_residual_retrieval import file_sha, load, save
from eval_full_head_evidence_budget import evaluation_labels
from eval_head_action_access import pick, two_candidates
from eval_head_conflict_checks import evaluate_policies
from eval_head_pair_consistency import keys
from eval_head_query_gate import NATIVE, rank_discount
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


READERS = ("support", "event_entity", "event_time")
LIVE = ("prior", *READERS)
FIXED = tuple(f"{role}_{part}" for role in READERS for part in ("nominee_only", "query_only"))
ARMS = (*LIVE, *FIXED, "mean_percentile", "worst_percentile")
CONTRASTS = tuple((a, "prior") for a in (*FIXED, "event_time", "mean_percentile", "worst_percentile"))
CONTRASTS += (("worst_percentile", "mean_percentile"),
              ("event_time_nominee_only", "event_entity_nominee_only"),
              ("event_time_query_only", "event_entity_query_only"))
ROUTE = {NATIVE[0]: NATIVE[1], NATIVE[1]: NATIVE[0],
         "musique": "pooled_train", "multihop_news": "pooled_train"}
DISCOUNTS = np.asarray([rank_discount(i) for i in (1, 2)])


def fitted_utility(features, model):
    z = (np.asarray(features) - np.asarray(model["center"])) / np.asarray(model["scale"])
    logits = z @ np.asarray(model["coef"]).T + np.asarray(model["intercept"])
    classes = sorted(map(int, model["classes"]))
    if classes != [-1, 0, 1] or logits.shape != (2, 3):
        raise ValueError("The archived multinomial fit has a different class order or feature shape")
    return (softmax(logits, axis=1) @ np.asarray(classes)) * DISCOUNTS


def replay_group(rows, scores, old, relation, mode, prior_mask, relation_mask):
    panel, domain = rows[0]["panel"], rows[0]["domain"]
    source = ROUTE[panel]
    withheld = domain if mode == "unseen_domain" and panel in NATIVE else None
    old_fit = old["fit"][f"{source}/without-{withheld}" if withheld is not None else source]
    alternatives = {role: relation["fit"][f"{mode}/{role}"][f"{source}/{withheld}"] for role in READERS}
    utilities = []
    for row in rows:
        key = keys(row)
        baseline = [row["features"][slot] for slot in (1, 2)]
        terms = scores[key]
        utilities.append({"prior": fitted_utility(baseline, old_fit).tolist()} | {
            role: fitted_utility([x + [gap] for x, gap in zip(baseline, terms[role], strict=True)], fit).tolist()
            for role, fit in alternatives.items()
        })
    quota = sum(row["quota"] for row in rows)
    chosen = {}
    nominees = []
    for values in utilities:
        nominees.append({role: 1 + int(np.argmax(v)) for role, v in values.items()})
    for role in LIVE:
        utility = {i: (n[role], utilities[i][role][n[role] - 1]) for i, n in enumerate(nominees)}
        chosen[role] = pick(range(len(rows)), utility, quota)
        for i, row in enumerate(rows):
            key = keys(row)
            target = prior_mask[key]["slots"]["all_both"] if role == "prior" else relation_mask[key]["slots"][role]
            if chosen[role].get(i, 0) != target:
                raise ValueError(f"Archived decisions differ at {mode}, {key}, {role}")
    for role in READERS:
        chosen[f"{role}_nominee_only"] = {i: nominees[i][role] for i in chosen["prior"]}
        chosen[f"{role}_query_only"] = {i: nominees[i]["prior"] for i in chosen[role]}
    original_candidate_utilities = np.asarray(
        [[v[role][n["prior"] - 1] for role in ("prior", "event_entity", "event_time")]
         for v, n in zip(utilities, nominees, strict=True)]
    )
    percentiles = rankdata(original_candidate_utilities, axis=0, method="average") / len(rows)
    for arm, summary in (("mean_percentile", percentiles.mean(axis=1)), ("worst_percentile", percentiles.min(axis=1))):
        chosen[arm] = pick(range(len(rows)), {i: (n["prior"], float(summary[i]))
                                             for i, n in enumerate(nominees)}, quota)
    if any(len(v) != quota for v in chosen.values()):
        raise ValueError("Crossed decisions changed the required per-domain edit quota")
    return [
        {k: row[k] for k in ("panel", "domain", "qid", "base", "quota")} |
        dict(slots={name: d.get(i, 0) for name, d in chosen.items()}, nominees=nominees[i],
             utilities=utilities[i], fixed_nominee_percentiles=percentiles[i].tolist())
        for i, row in enumerate(rows)
    ]


def freeze(args):
    started = perf_counter()
    source, gate, old, relation = (load(getattr(args, k)) for k in ("source", "gate", "prior", "relation"))
    source_sha = file_sha(args.source)
    if (digest(source["rows"]) != source["rows_sha256"]
        or digest(gate["rows"]) != gate["rows_sha256"]
        or old["source_sha256"] != source_sha
        or relation["pair_sha256"] != source_sha
        or file_sha(args.gate) != old["previous_sha256"]
        or file_sha(args.prior) != relation["original_action_sha256"]
        or digest([old["runs"][k] for k in ("panel_holdout", "unseen_domain")]) != old["digest"]
        or digest(relation["runs"]) != relation["rows_sha256"]
        or digest(relation["gaps"]) != relation["gaps_sha256"]):
        raise ValueError("Input fit, source and ranking lineage disagree")
    rows = two_candidates(args.archive, source, gate["rows"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"], row["domain"]].append(row)
    gaps = {keys(r): r["by_arm"] for r in relation["gaps"]}
    decisions = {}
    for mode, prior in old["runs"].items():
        before = {keys(r): r for r in prior}
        after = {keys(r): r for r in relation["runs"][mode]}
        if not len(before) == len(after) == len(gaps) == len(rows) == 659:
            raise ValueError("Both source policies must cover all archived questions")
        decisions[mode] = [r for local in groups.values()
                           for r in replay_group(local, gaps, old, relation, mode, before, after)]
    save(args.output, dict(
        runs=decisions, rows_sha256=digest(decisions), manifests=source["manifests"],
        prior_sha256=file_sha(args.prior), relation_sha256=file_sha(args.relation),
        pair_sha256=source_sha, freeze_seconds=perf_counter() - started,
        historical_reader_costs=relation["costs"],
    ))
    print("Frozen crossed query and candidate choices on", len(rows), "queries", flush=True)


def oracle(rows, labels):
    buckets = defaultdict(list)
    for row in rows:
        gold = labels[row["domain"], str(row["qid"])]
        base = row["base"]
        start = ndcg_at_k(base, gold)
        gains = []
        for slot in (1, 2):
            new = base.copy()
            new[0], new[slot] = new[slot], new[0]
            gains.append(ndcg_at_k(new, gold) - start)
        incumbent = row["slots"]["prior"]
        buckets[row["domain"]].append(dict(
            chosen=bool(incumbent), quota=bool(row["quota"]), gains=gains,
            prior_nominee=gains[row["nominees"]["prior"] - 1],
        ))
    outputs = defaultdict(list)
    for subset in buckets.values():
        quota = sum(q["quota"] for q in subset)
        if quota != sum(q["chosen"] for q in subset):
            raise ValueError("The reference policy did not expend the archived quota")
        values = {
            "nominee_only": sum(max(q["gains"]) for q in subset if q["chosen"]),
            "query_only": sum(sorted((q["prior_nominee"] for q in subset), reverse=True)[:quota]),
            "both": sum(sorted((max(q["gains"]) for q in subset), reverse=True)[:quota]),
        }
        for arm, value in values.items():
            outputs[arm].append(value / len(subset))
    return {arm: mean(v) for arm, v in outputs.items()}


def score(args):
    started = perf_counter()
    packet = load(args.predictions)
    if digest(packet["runs"]) != packet["rows_sha256"]:
        raise ValueError("Frozen cross predictions changed")
    results = evaluate_policies(args, packet, ARMS, CONTRASTS)
    for mode, rows in packet["runs"].items():
        groups = defaultdict(list)
        for row in rows:
            groups[row["panel"]].append(row)
        for panel, local in groups.items():
            info = results[mode][panel]
            if mode != "panel_holdout" and panel not in NATIVE:
                continue
            label_args = argparse.Namespace(archive=args.archive, data_root=args.data_root if panel in NATIVE else args.external)
            labels = evaluation_labels(dict(panel=panel, rows=local, rows_sha256=digest(local),
                                            **packet["manifests"][panel]), label_args)
            score_by_arm = info["scores"]
            bounds = oracle(local, labels)
            baseline = score_by_arm["prior"] - score_by_arm["base"]
            info["oracle_gain_above_prior"] = {a: v - baseline for a, v in bounds.items()}
            info["interactions"] = {}
            for role in READERS:
                candidate_only = score_by_arm[f"{role}_nominee_only"]
                query_only = score_by_arm[f"{role}_query_only"]
                info["interactions"][role] = score_by_arm[role] - candidate_only - query_only + score_by_arm["prior"]
                for arm, value in (("nominee_only", candidate_only), ("query_only", query_only), ("both", score_by_arm[role])):
                    ceiling = score_by_arm["base"] + bounds[arm]
                    if value > ceiling and not isclose(value, ceiling, abs_tol=1e-12):
                        raise ValueError("An observed action exceeded its matched-label oracle")
    cost = dict(prepare_cpu_seconds=packet["freeze_seconds"], evaluation_seconds=perf_counter() - started,
                model_calls=0, prompt_tokens=0, gpu_seconds=0, gpu_peak_allocated=0, paid_api_calls=0)
    save(args.output, dict(results=results, prediction_sha256=file_sha(args.predictions), cost=cost,
                          historical_reader_costs=packet["historical_reader_costs"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage, run, names in (("freeze", freeze, ("source", "gate", "prior", "relation")),
                              ("score", score, ("predictions", "data-root", "external"))):
        p = sub.add_parser(stage)
        for name in (*names, "archive", "output"):
            p.add_argument("--" + name, type=Path, required=True)
        p.set_defaults(run=run)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh path")
    args.run(args)


if __name__ == "__main__":
    main()
