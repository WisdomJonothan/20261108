"""Compare fixed rank-ten admission with ordinary fusion for the same BGE nominees."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_deep_shortlist_landing import read_folds
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed, score
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


SOURCES = ("raw_deep10", "semantic_deep10")
REFERENCE = "raw30_fusion"


def freeze(args):
    start = perf_counter()
    baseline, prepared, previous = map(load, (args.baseline, args.prepared, args.previous))
    if (digest(baseline["rows"]) != baseline["sha256"]
            or digest(prepared["panels"]) != prepared["sha256"]
            or digest(previous["rows"]) != previous["sha256"]
            or previous["baseline_sha256"] != file_sha(args.baseline)
            or previous["prepared_sha256"] != file_sha(args.prepared)):
        raise ValueError("The original matched study inputs changed")
    panels = {key(question): (question, logits) for question, logits in
              read_folds(prepared, baseline, args.work, previous["physical_cost"])}
    originals = indexed(previous["rows"])
    if len(panels) != 126 or set(originals) != set(indexed(baseline["rows"])):
        raise ValueError("The study must keep all 1,211 topics and the same 126 edit topics")

    rows = []
    for base in baseline["rows"]:
        topic = key(base)
        original = originals[topic]
        head = base["ranks"][REFERENCE]
        row = {field: base[field] for field in ("domain", "qid", "component", "logical_inputs")}
        row["ranks"] = {name: base["ranks"][name] for name in ("raw30_ce", REFERENCE, "raw100_fusion")}
        for source in SOURCES:
            ordinary = original["ranks"][f"{source}_fusion"]
            forced = guarded = head
            if topic in panels:
                question, logits = panels[topic]
                pool = question["shortlists"][source]
                nominee = original["nominees"][source]
                if nominee != max(pool, key=logits.__getitem__) or set(pool) & set(head):
                    raise ValueError("The shortlist and BGE choice must match the original replay")
                forced = [*head[:9], nominee]
                if logits[nominee] > base["logits"][head[-1]]:
                    guarded = forced
                row.setdefault("alternatives", {})[source] = pool
            elif ordinary != head:
                raise ValueError("Unexpected revision outside the original experiment topics")
            row["ranks"].update({f"{source}_ordinary": ordinary, f"{source}_forced": forced,
                                 f"{source}_guarded": guarded})
        rows.append(row)

    save(args.output, dict(rows=rows, sha256=digest(rows), judges=baseline["judges"],
                          parents={name: file_sha(getattr(args, name)) for name in
                                   ("baseline", "prepared", "previous")},
                          extra_inference=dict(model_inputs=0, input_tokens=0, gpu_seconds=0, paid_calls=0),
                          wall_seconds=perf_counter()-start))


def bounds(args):
    packet = load(args.predictions)
    if digest(packet["rows"]) != packet["sha256"]:
        raise ValueError("Frozen rankings changed")
    labels = {}
    for domain, checksum in packet["judges"].items():
        path = args.data/domain/"qrels_train.txt"
        if file_sha(path) != checksum:
            raise ValueError("The official TRAIN judgments changed")
        labels[domain] = load_qrels(path)

    groups = defaultdict(list)
    for row in packet["rows"]:
        domain, qid = key(row)
        gold = labels[domain][qid]
        head = row["ranks"][REFERENCE]
        original = ndcg_at_k(head, gold)
        deltas = {}
        for source in SOURCES:
            forced = row["ranks"][f"{source}_forced"]
            pool = row.get("alternatives", {}).get(source, [])
            deltas[f"{source}_accept_only_helpful"] = max(0., ndcg_at_k(forced, gold)-original)
            for name, slots in (("known_positive_at_10", [9]), ("known_positive_at_8_to_10", range(7, 10))):
                candidates = (ndcg_at_k([*head[:slot], doc, *head[slot+1:]], gold)-original
                              for doc in pool if doc in gold for slot in slots)
                deltas[f"{source}_{name}"] = max(0., max(candidates, default=0.))
        groups[domain].append(deltas)
    per_domain = {domain: {arm: mean(row[arm] for row in rows) for arm in rows[0]}
                  for domain, rows in groups.items()}
    macro = {arm: mean(domain[arm] for domain in per_domain.values()) for arm in deltas}
    save(args.output, dict(macro_ndcg_gains=macro, domain_ndcg_gains=per_domain,
                          helpful_topics={arm: sum(row[arm] > 0 for rows in groups.values() for row in rows)
                                          for arm in macro},
                          diagnostic_only=True, predictions_sha256=file_sha(args.predictions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, run, parameters in (("freeze", freeze, ("baseline", "prepared", "previous", "work")),
                                  ("score", score, ("predictions", "data")),
                                  ("bounds", bounds, ("predictions", "data"))):
        command = stages.add_parser(name)
        command.set_defaults(run=run)
        for parameter in (*parameters, "output"):
            command.add_argument("--"+parameter, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    args.run(args)


if __name__ == "__main__":
    main()
