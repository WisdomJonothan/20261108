"""Independently check fixed-width candidate scores and model cost ledgers."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from pytrec_eval import RelevanceEvaluator

from conditional_residual_retrieval import file_sha, load
from cross_source_rank_roles import key
from eval_deep_cutoff_reader import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "measured", "predictions", "scored"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    measured, prediction, scored = map(load, (args.measured, args.predictions, args.scored))
    if (prediction["measurement_sha256"] != file_sha(args.measured)
            or scored["predictions_sha256"] != file_sha(args.predictions)):
        raise ValueError("The scored output and frozen predictions differ")

    by_domain = defaultdict(list)
    model_by_domain = defaultdict(list)
    for row in prediction["rows"]:
        by_domain[row["domain"]].append(row)
    for row in measured["rows"]:
        model_by_domain[row["domain"]].append(row)
    outcomes = {key(row): row for row in scored["rows"]}
    if len(outcomes) != 1211 or len(by_domain) != 13:
        raise ValueError("Unexpected TRAIN panel")

    comparisons = 0
    domain_scores = defaultdict(list)
    for domain, rows in by_domain.items():
        labels = {str(row["qid"]): {} for row in rows}
        with (args.data / domain / "qrels_train.txt").open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    topic, _, doc, grade = line.split()
                    labels[topic][doc] = int(grade) > 0
        # Include a zero judgment for a topic with no recorded positives.
        for judgments in labels.values():
            if not judgments:
                judgments["__no_judgments__"] = 0
        evaluator = RelevanceEvaluator(labels, {"ndcg_cut.10"})
        edit_ids = {str(row["qid"]) for row in rows if row["choices"]}
        rated = {str(row["qid"]): row for row in model_by_domain[domain]}
        if len(rated) != len(model_by_domain[domain]) or set(rated) != edit_ids:
            raise ValueError("A semantic measurement was missing or duplicated")

        for arm in ("mxbai", *ARMS):
            runs = {}
            for row in rows:
                _, topic = key(row)
                slate = row["docs"][:30]
                choice = row["choices"].get(arm)
                if choice is not None:
                    deep = row["docs"][30:]
                    if choice not in deep:
                        raise ValueError("An admission lies outside raw ranks 101–300")
                    slate[-1] = choice
                if len(slate) != len(set(slate)) or len(slate) != 30:
                    raise ValueError("The 30-document budget changed")
                positive = labels[topic]
                ordered = sorted(slate, key=lambda doc: positive.get(doc, 0), reverse=True)
                runs[topic] = {doc: 30 - i for i, doc in enumerate(ordered)}
            values = evaluator.evaluate(runs)
            if set(values) != set(runs):
                raise ValueError("The reference scorer dropped a question")
            for topic, result in values.items():
                expected = outcomes[domain, topic]
                target = expected["baseline"]
                if arm != "mxbai":
                    target += expected["arms"][arm]["delta"]
                if not isclose(result["ndcg_cut_10"], target, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Independent nDCG mismatch for {domain}/{topic}/{arm}")
                comparisons += 1
            domain_scores[arm].append(mean(result["ndcg_cut_10"] for result in values.values()))

        ledger = next((row for row in measured["costs"] if row["group"] == f"train-{domain}"), None)
        if ledger is None or ledger["queries"] != len(rated):
            raise ValueError("Missing domain cost ledger")
        if ledger["calls"] != sum(len(row["tokens"]) for row in rated.values()):
            raise ValueError("The input count disagrees with the per-document ledger")
        if ledger["tokens"] != sum(sum(row["tokens"].values()) for row in rated.values()):
            raise ValueError("The token count disagrees with the per-document ledger")

    if not isclose(mean(domain_scores.pop("mxbai")), scored["baseline"], abs_tol=1e-12):
        raise ValueError("The macro baseline disagrees with the independent scores")
    for arm, values in domain_scores.items():
        if not isclose(mean(values), scored["summary"][arm]["oracle30"], abs_tol=1e-12):
            raise ValueError(f"Macro score mismatch for {arm}")
    calls = sum(row["calls"] for row in measured["costs"])
    tokens = sum(row["tokens"] for row in measured["costs"])
    if calls != 25326 or len(measured["costs"]) != 13 or measured["paid_api_calls"] != 0:
        raise ValueError("Unexpected number of model or API calls")
    print(f"Verified {comparisons} scores, {calls} inputs and {tokens} prompt tokens.")


if __name__ == "__main__":
    main()
