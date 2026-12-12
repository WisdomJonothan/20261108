"""Measure how a fixed supplement to the raw top 100 changes the final ranking."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from eval_deep_cutoff_bge import indexed, rank, score, write_inputs
from eval_train_deep_candidate_compression import VIEWS, read_ranks
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


EXTRA = 30
SOURCES = ("raw", "guided")


def prepare(args):
    start = perf_counter()
    base, subset, guidance = map(load, (args.baseline, args.subset, args.guidance))
    if digest(base["rows"]) != base["sha256"] or len(base["rows"]) != 1211:
        raise ValueError("Use the complete original BGE baseline")
    originals = indexed(base["rows"])
    guidance_rows = indexed(guidance["rows"])
    if set(guidance_rows) != set(originals):
        raise ValueError("The original guidance bank does not cover the BGE roster")
    groups = defaultdict(list)
    subset_rows = indexed(subset["rows"])
    for topic, row in subset_rows.items():
        if row["split"] != "train" or topic not in originals:
            raise ValueError("Expected held-out official TRAIN studies")
        groups[topic[0]].append(originals[topic])
    if len(subset_rows) != 183 or set(groups) != set(base["judges"]):
        raise ValueError("Use the existing 183-topic confirmation roster")

    panels, run_hashes = defaultdict(list), {}
    view_names = VIEWS[1:]
    for domain, rows in sorted(groups.items()):
        run = args.runs/f"dense_mxbai_{domain}_train.trec"
        bank = read_ranks(run, {key(row)[1] for row in rows})
        run_hashes[domain] = file_sha(run)
        for row in rows:
            d, qid = key(row)
            head = bank[qid][:100]
            tail = bank[qid][100:300]
            if [doc for _, _, doc in head[:30]] != row["docs"] or len(tail) != 200:
                raise ValueError("The original raw candidate list changed")
            views = guidance_rows[d, qid]["source_ranks"]

            def guide_rank(candidate):
                position, _, doc = candidate
                credit = sum(1/(60+views[view][doc]) for view in view_names if doc in views[view])
                return -(1/(60+position) + credit/len(view_names))

            shortlists = {"raw": [doc for _, _, doc in tail[:EXTRA]],
                          "guided": [doc for _, _, doc in sorted(tail, key=guide_rank)[:EXTRA]]}
            bridge = head[29][2]
            docs = list(dict.fromkeys([bridge, *shortlists["raw"], *shortlists["guided"]]))
            selected = set(docs)
            panels[row["fold"]].append(dict(domain=d, qid=qid, bridge=bridge,
                                            document_ids=docs, shortlists=shortlists,
                                            dense={doc: value for _, value, doc in head+tail if doc in selected}))
    input_hashes = write_inputs(args, originals, panels)
    save(args.output, dict(panels=panels, sha256=digest(panels), input_hashes=input_hashes,
                          baseline_sha256=file_sha(args.baseline), subset_sha256=file_sha(args.subset),
                          guidance_sha256=file_sha(args.guidance), rank_hashes=run_hashes,
                          view_names=view_names, extra_documents=EXTRA, wall_seconds=perf_counter()-start))


def anchored(docs, original, logits, dense):
    ce_values = [logits[doc] for doc in original]
    dense_values = [dense[doc] for doc in original]
    ce_mean, dense_mean = mean(ce_values), mean(dense_values)
    ce_scale, dense_scale = pstdev(ce_values), pstdev(dense_values)

    def grade(doc):
        ce = (logits[doc]-ce_mean)/ce_scale if ce_scale > 1e-12 else 0.
        retrieval = (dense[doc]-dense_mean)/dense_scale if dense_scale > 1e-12 else 0.
        return ce+retrieval

    return sorted(docs, key=grade, reverse=True)


def freeze(args):
    started = perf_counter()
    baseline, prepared = map(load, (args.baseline, args.prepared))
    if (digest(baseline["rows"]) != baseline["sha256"] or digest(prepared["panels"]) != prepared["sha256"]
            or prepared["baseline_sha256"] != file_sha(args.baseline)):
        raise ValueError("Frozen baseline or supplementary candidate lists changed")
    original = indexed(baseline["rows"])
    rows, costs = [], {}
    for fold, panel in prepared["panels"].items():
        identity = baseline["folds"][fold]
        archive = args.archive/f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz"
        retrieval = args.crossfit/f"fold{fold}"/"held-retrieval.json.gz"
        measurement = args.work/f"fold{fold}-scores.json.gz"
        if file_sha(archive) != identity["archive"] or file_sha(retrieval) != identity["retrieval"]:
            raise ValueError("The original 100-document score cache changed")
        ce, retrieval_rows, fresh = map(load, (archive, retrieval, measurement))
        if (digest(fresh["rows"]) != fresh["row_sha256"] or fresh["model_sha256"] != identity["model"]
                or fresh["recipe"] != identity["recipe"] or fresh["crossfit_snapshot"] != identity["snapshot"]
                or fresh["new_cost"].get("inference_dtype", "float16") != "float16"
                or any(fresh[name] != value for name, value in prepared["input_hashes"][fold].items())):
            raise ValueError("A supplementary measurement has the wrong input or scoring recipe")
        old, raw = indexed(ce["rows"]), indexed(retrieval_rows["rows"])
        costs[fold] = fresh["new_cost"] | {"measurement_sha256": file_sha(measurement),
                                         "scored_documents": sum(len(r["docs"]) for r in fresh["rows"])}
        for item, new in zip(panel, fresh["rows"], strict=True):
            topic = key(item)
            base, cached, dense_cache = original[topic], old[topic], raw[topic]
            docs, bridge = cached["docs"], item["bridge"]
            if (key(new) != topic or new["docs"] != item["document_ids"] or docs != dense_cache["docs"]
                    or new["query_sha256"] != cached["query_sha256"] or new["query_sha256"] != base["query_sha256"]):
                raise ValueError("Cached scores and new candidates belong to different requests")
            original_logits = dict(zip(docs, (r["score"] for r in cached["documents"]), strict=True))
            original_dense = dict(zip(docs, dense_cache["dense"], strict=True))
            additions = dict(zip(new["docs"], new["documents"], strict=True))
            if set(additions) & set(docs) != {bridge} or original_dense[bridge] != item["dense"][bridge]:
                raise ValueError("Expected only one shared bridge candidate")
            ledgers = ["model_inputs", "input_tokens"]
            if [additions[bridge][field] for field in ledgers] != base["ledger"][bridge]:
                raise ValueError("The remeasured bridge used different windows")
            logits = {doc: addition["score"] for doc, addition in additions.items()} | original_logits
            dense = item["dense"] | original_dense
            reference = base["ranks"]["raw100_fusion"]
            if anchored(docs, docs, logits, dense)[:10] != reference:
                raise ValueError("The anchored scores failed to reconstruct the top-100 fusion")
            rankings = {name: base["ranks"][name] for name in ("raw100_fusion", "raw100_ce")}
            pools, inputs = {"raw100": docs}, {}
            for source in SOURCES:
                supplement = item["shortlists"][source]
                if len(set(supplement)) != EXTRA or set(supplement) & set(docs):
                    raise ValueError("The equal-width deep supplement changed")
                pool = [*docs, *supplement]
                name = f"wide_{source}"
                pools[name] = pool
                rankings[name+"_anchor"] = anchored(pool, docs, logits, dense)[:10]
                rankings[name+"_joint"] = rank(pool, logits, dense, True)[:10]
                rankings[name+"_ce"] = rank(pool, logits, dense, False)[:10]
                inputs[name] = [total+sum(additions[doc][field] for doc in supplement)
                                for total, field in zip(base["logical_inputs"]["100"], ledgers, strict=True)]
            remeasured = logits | {bridge: additions[bridge]["score"]}
            rows.append({field: base[field] for field in ("domain", "qid", "fold", "component", "logical_inputs")}
                        | dict(ranks=rankings, pools=pools, replacement_inputs=inputs,
                               bridge_delta=remeasured[bridge]-logits[bridge],
                               bridge_top10_changed=anchored(docs, docs, remeasured, dense)[:10] != reference))
    if len(indexed(rows)) != 183 or set(row["domain"] for row in rows) != set(baseline["judges"]):
        raise ValueError("The frozen order missed topics or domains")
    save(args.output, dict(rows=rows, sha256=digest(rows), judges=baseline["judges"], physical_cost=costs,
                          prepared_sha256=file_sha(args.prepared), wall_seconds=perf_counter()-started))


def evaluate(args):
    packet = load(args.predictions)
    references = {arm: "raw100_ce" if arm.endswith("_ce") else "raw100_fusion"
                  for arm in packet["rows"][0]["ranks"]}
    comparisons = [(f"wide_guided_{suffix}", f"wide_raw_{suffix}") for suffix in ("anchor", "joint", "ce")]
    comparisons.extend((f"wide_{source}_joint", f"wide_{source}_anchor") for source in SOURCES)
    score(args, expected_topics=183, references=references, extra_contrasts=comparisons)


def bounds(args):
    packet = load(args.predictions)
    if digest(packet["rows"]) != packet["sha256"]:
        raise ValueError("Frozen ranking and candidate lists changed")
    judged = {}
    for domain, identity in packet["judges"].items():
        path = args.data/domain/"qrels_train.txt"
        if file_sha(path) != identity:
            raise ValueError("Official TRAIN judgments changed")
        judged[domain] = load_qrels(path)
    rows, domains = [], defaultdict(list)
    for row in packet["rows"]:
        domain, qid = key(row)
        positives = judged[domain][qid]
        grades = {arm: ndcg_at_k([doc for doc in pool if doc in positives][:10], positives)
                  for arm, pool in row["pools"].items()}
        new_counts = {arm: len(set(pool[100:]) & set(positives)) for arm, pool in row["pools"].items()}
        result = dict(domain=domain, qid=qid, oracle=grades, relevant_supplement=new_counts)
        domains[domain].append(result)
        rows.append(result)
    macro = {arm: mean(mean(row["oracle"][arm] for row in group) for group in domains.values()) for arm in grades}
    save(args.output, dict(rows=rows, macro=macro, diagnostic_only=True,
                          predictions_sha256=file_sha(args.predictions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, action, inputs in (("prepare", prepare, ("baseline", "subset", "guidance", "runs", "crossfit", "work")),
                                 ("freeze", freeze, ("baseline", "prepared", "archive", "crossfit", "work")),
                                 ("score", evaluate, ("predictions", "data")),
                                 ("bounds", bounds, ("predictions", "data"))):
        sub = stages.add_parser(name)
        sub.set_defaults(action=action)
        for field in (*inputs, "output"):
            sub.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    args.action(args)


if __name__ == "__main__":
    main()
