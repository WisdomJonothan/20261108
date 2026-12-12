"""Count reachable evidence steps and the cost of displacing rank thirty."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from eval_deep_cutoff_exchange import HEAD


def audit(row, steps, choices):
    docs = row["docs"]
    retained = set(docs[:HEAD])
    incumbent = docs[HEAD]
    deep = set(docs[HEAD + 1:])
    base = {step for step, ids in steps.items() if (retained | {incumbent}) & ids}
    lost = {step for step in base if incumbent in steps[step] and not retained & steps[step]}
    gains = Counter(doc for step, ids in steps.items() if step not in base for doc in ids & deep)
    possible_net = max((gains[doc] - sum(doc not in steps[step] for step in lost)
                        for doc in deep), default=0)
    return dict(
        steps=len(steps),
        base=len(base),
        reachable=sum(bool(ids & deep) for step, ids in steps.items() if step not in base),
        at_risk=len(lost),
        best_net=max(0, possible_net),
        arms={arm: dict(new=gains[doc], lost=sum(doc not in steps[step] for step in lost))
              for arm, doc in choices.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "predictions", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    start = perf_counter()
    source = load(args.predictions)["rows"]
    domains = {row["domain"] for row in source}
    paths = {d: args.data / d / "qrels_steps_train.txt" for d in domains}
    judgments = {d: read_steps(p) for d, p in paths.items()}
    rows = []
    for row in source:
        domain, topic = row["domain"], str(row["qid"])
        steps = judgments[domain].get(topic)
        if not steps:
            continue
        choices = row.get("choices")
        if choices is None:
            choices = {arm: doc for arm, doc in row["edits"].items()
                       if doc is not None and arm in ("pointwise_same_queries", "context_swap")}
        rows.append(dict(domain=domain, qid=topic, **audit(row, steps, choices)))
    all_arms = sorted({arm for row in rows for arm in row["arms"]})
    fixed = [row for row in rows if row["arms"]]
    summary = {}
    for name, panel in (("all_annotated", rows), ("edited_and_annotated", fixed)):
        summary[name] = dict(
            queries=len(panel),
            total_steps=sum(row["steps"] for row in panel),
            queries_with_uncovered_reachable_steps=sum(row["reachable"] > 0 for row in panel),
            uncovered_reachable_steps=sum(row["reachable"] for row in panel),
            queries_with_positive_one_swap_step_gain=sum(row["best_net"] > 0 for row in panel),
            step_gain_if_best_or_keep=sum(row["best_net"] for row in panel),
            arms={arm: {metric: sum(row["arms"].get(arm, {}).get(metric, 0) for row in panel)
                        for metric in ("new", "lost")} for arm in all_arms},
        )
    save(args.output, dict(summary=summary, rows=rows, predictions_sha256=file_sha(args.predictions),
                          judgments={d: file_sha(path) for d, path in paths.items()},
                          wall_seconds=perf_counter() - start))
    print(summary)


if __name__ == "__main__":
    main()
