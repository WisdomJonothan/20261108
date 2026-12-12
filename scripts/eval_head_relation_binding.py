"""Freeze matched evidence policies, then score the native and independent panels."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from eval_head_conflict_checks import evaluate_policies, fit_policies, inputs, measurement_ledger
from eval_head_pair_consistency import keys
from score_head_relation_binding import INSTRUCTIONS
from score_query_fusion_ce import digest


ARMS = ("prior", "support", "event_entity", "event_time")
CONTRASTS = (("event_time", "event_entity"), ("event_time", "support"),
             ("event_time", "prior"), ("event_time", "base"),
             ("event_entity", "support"), ("support", "prior"))


def add_gap(rows, scores, role):
    output = []
    for row in rows:
        values = scores[keys(row)]["logits"][role]
        features = {i: [*x, values[i] - values[0]] for i, x in row["features"].items()}
        output.append(row | {"features": features})
    return output


def freeze(args):
    start = perf_counter()
    source, previous, measured, rows, book = inputs(args, INSTRUCTIONS)
    broad = load(args.broad)
    if (measured["identity"]["instructions"] != INSTRUCTIONS or
            broad["lock_sha256"] != measured["lock_sha256"] or
            broad["weights"] != measured["weights"] or broad["tokenizer"] != measured["tokenizer"] or
            digest(broad["rows"]) != broad["rows_sha256"] or
            [(keys(r), r["docs"]) for r in broad["rows"]] != [(keys(r), r["docs"]) for r in measured["rows"]]):
        raise ValueError("Support measurements must use the same frozen checkpoint and excerpts")
    archive_support = {keys(r): r for r in broad["rows"]}
    for group in broad["costs"]:
        if group["by_arm"]["support"]["calls"] != 3 * group["queries"]:
            raise ValueError("Archived support did not use three judgments per query")
    arms = {role: add_gap(rows, book, role) for role in INSTRUCTIONS}
    arms["support"] = add_gap(rows, archive_support, "support")
    decisions, fits, audit = fit_policies(args, previous, rows, arms)
    gaps = [
        {k: row[k] for k in ("panel", "domain", "qid")} |
        {"by_arm": {arm: [data[i]["features"][slot][-1] for slot in (1, 2)]
                    for arm, data in arms.items()}}
        for i, row in enumerate(rows)
    ]
    save(args.output, dict(
        runs=decisions, rows_sha256=digest(decisions), fit=fits, manifests=source["manifests"],
        gaps=gaps, gaps_sha256=digest(gaps),
        costs=broad_role_costs(measured, broad), measured_sha256=file_sha(args.measured),
        measurement_wall_seconds=measured["end_to_end_seconds"],
        broad_sha256=file_sha(args.broad), original_action_sha256=file_sha(args.prior_action),
        pair_sha256=file_sha(args.pair_scores), support_audit_sha256=audit,
        freeze_seconds=perf_counter() - start,
    ))
    print("Frozen matched relation policies on", len(rows), "queries", flush=True)


def broad_role_costs(measured, broad):
    panels = defaultdict(list)
    historical = defaultdict(list)
    for row in measured["costs"]:
        panels[row["panel"]].append(row)
    for row in broad["costs"]:
        historical[row["panel"]].append(row)
    output = {}
    for panel, rows in [*panels.items(), ("all", measured["costs"])]:
        old = broad["costs"] if panel == "all" else historical[panel]
        output[panel] = measurement_ledger(rows, INSTRUCTIONS) | measurement_ledger(old, ("support",))
    return output


def visibility_counts(audit, runs):
    output = {}
    for mode, rows in runs.items():
        by_id = {keys(r): r for r in rows}
        output[mode] = {}
        for panel in ("reteco-183", "reteco-242"):
            states = defaultdict(Counter)
            for row in audit["rows"][panel]:
                decision = by_id[panel, row["domain"], str(row["qid"])]
                if [d["docid"] for d in row["documents"]] != decision["base"][:3]:
                    raise ValueError("Visibility states and candidate documents disagree")
                for doc in row["documents"]:
                    if not doc["helpful"]:
                        continue
                    group = states[doc["state"]]
                    group["available"] += 1
                    group["original_direct"] += doc["allowed"]
                    for arm, slot in decision["slots"].items():
                        group[arm] += (slot == doc["slot"])
            output[mode][panel] = dict(states)
    return output


def raw_pair_accuracy(audit, records):
    scores = {keys(row): row["by_arm"] for row in records}
    results = {}
    for panel, rows in audit["rows"].items():
        outcomes = defaultdict(lambda: defaultdict(list))
        for row in rows:
            gaps = scores[panel, row["domain"], str(row["qid"])]
            first, *challengers = row["documents"]
            for i, challenger in enumerate(challengers):
                gold_difference = int(challenger["gold"]) - int(first["gold"])
                if gold_difference == 0:
                    continue
                for role, values in gaps.items():
                    agreement = gold_difference * values[i]
                    value = 0.5 if agreement == 0 else float(agreement > 0)
                    outcomes[role][row["domain"]].append(value)
        results[panel] = {
            role: dict(pairs=sum(map(len, by_domain.values())),
                       correct=sum(map(sum, by_domain.values())),
                       domain_macro=mean(mean(v) for v in by_domain.values()))
            for role, by_domain in outcomes.items()
        }
    return results


def score(args):
    start = perf_counter()
    packet, audit = load(args.predictions), load(args.visibility_audit)
    if (digest(packet["runs"]) != packet["rows_sha256"] or digest(packet["gaps"]) != packet["gaps_sha256"] or
            audit["source_sha256"] != packet["pair_sha256"]):
        raise ValueError("Frozen predictions or original excerpt lineage mismatch")
    results = evaluate_policies(args, packet, ARMS, CONTRASTS)
    save(args.output, dict(
        results=results, visibility=visibility_counts(audit, packet["runs"]), costs=packet["costs"],
        raw_pair_preferences=raw_pair_accuracy(audit, packet["gaps"]),
        prediction_sha256=file_sha(args.predictions), audit_sha256=file_sha(args.visibility_audit),
        measurement_wall_seconds=packet["measurement_wall_seconds"],
        freeze_seconds=packet["freeze_seconds"], score_seconds=perf_counter() - start, paid_api_calls=0,
    ))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for stage, run, names in (
        ("freeze", freeze, ("pair-scores", "prior-gate", "prior-action", "measured", "broad")),
        ("score", score, ("predictions", "external", "visibility-audit")),
    ):
        parser = sub.add_parser(stage)
        for name in (*names, "archive", "data-root", "output"):
            parser.add_argument("--" + name, type=Path, required=True)
        parser.set_defaults(run=run)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    args.run(args)


if __name__ == "__main__":
    main()
