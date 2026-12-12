"""Compare equal-length CE evidence windows for candidates unique to query guidance."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from eval_query_guidance_reranking import MODEL_SHA, RECIPE
from eval_source_rank_fusion import order_pool
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


VIEWS = ("head", "question", "action")
METHODS = ("ce", "slot_rrf", "all_source_rrf")
FOLDS = ("fold0", "fold1", "fold2")


def evidence_starts(tokenizer, ids, question_terms, actions, terms):
    length, stride = RECIPE["window"], RECIPE["stride"]
    last = max(0, len(ids) - length)
    starts = sorted(set(range(0, last + 1, stride)) | {last})
    snippets = [terms(tokenizer.decode(ids[i:i + length])) for i in starts]
    query = [len(words & question_terms) for words in snippets]
    # Squared count divided by action length favors both overlap and action specificity.
    support = [max((len(words & a)**2 / len(a) for a in actions), default=0.0)
               for words in snippets]
    whole = max(range(len(starts)), key=query.__getitem__)
    action = max(range(len(starts)), key=lambda i: (support[i], query[i]))
    return dict(zip(VIEWS, (0, starts[whole], starts[action]), strict=True))


def inputs(args):
    from retrieve_official_query_guidance import load_query_guidance

    source, retrieval = (load(p) for p in (args.source, args.retrieval))
    if set(source["runs"]) != set(FOLDS):
        raise ValueError("Expected the complete three-fold confirmation roster")
    folds = {}
    wanted = defaultdict(set)
    for fold in FOLDS:
        bank = source["runs"][fold]
        score_path = args.work / f"{fold}-measured.private.json.gz"
        locked = load(args.work / f"{fold}-inputs.private.json.gz")
        archived = load(score_path)
        if (file_sha(score_path) != bank["measurement_sha256"] or
                digest(bank["rows"]) != bank["rows_sha256"] or
                digest(archived["rows"]) != archived["row_sha256"] or
                digest(locked["rows"]) != archived["input_sha256"] or
                archived["model_sha256"] != bank["model_sha256"] or archived["recipe"] != RECIPE):
            raise ValueError(f"Score lineage changed for {fold}")
        fold_rows = []
        for row, r, data in zip(bank["rows"], archived["rows"], locked["rows"], strict=True):
            if (any(row[k] != r[k] or r[k] != data[k] for k in ("domain", "qid")) or
                    data["docs"] != r["docs"] or digest(data["query"]) != r["query_sha256"]):
                raise ValueError("Cached query and candidate identities differ")
            original, pool = row["original"], row["candidates"]
            archive = dict(zip(r["docs"], r["documents"], strict=True))
            scores = {d: item["score"] for d, item in archive.items()}
            replay = order_pool(pool, scores, row["source_ranks"], original)
            replay["original_rrf"] = order_pool(original, scores, {}, original)["slot_rrf"]
            if replay != row["ranks"]:
                raise ValueError(f"Archive rank replay failed for {row['domain']}/{row['qid']}")
            old = set(original)
            novel = [d for d in pool if d not in old]
            wanted[row["domain"]].update(novel)
            fold_rows.append((row, data["query"], novel, archive))
        folds[fold] = (archived["crossfit_snapshot"], fold_rows)
    if sum(len(v[1]) for v in folds.values()) != 1022 or len(wanted) != 13:
        raise ValueError("Expected 1,022 official TRAIN questions from 13 domains")

    documents, guidance = {}, {}
    for domain, ids in wanted.items():
        base = args.data_root / domain
        for name in ("guidance_train.jsonl", "documents.jsonl"):
            if file_sha(base / name) != retrieval["sources"][domain][name]:
                raise ValueError(f"Official source hash differs for {domain}/{name}")
        guidance[domain] = load_query_guidance(base / "guidance_train.jsonl")
        selected = {}
        with (base / "documents.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row["id"] in ids:
                        selected[row["id"]] = row["content"]
        if set(selected) != ids:
            raise ValueError(f"Missing guidance candidates in {domain}")
        documents[domain] = selected
    print("Verified original rankings, query guidance and document corpus for all three folds", flush=True)
    return folds, documents, guidance


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from benchmark_pairwise_replacement_v2 import terms
    from crossfit_snapshot import restore_snapshot
    from train_ce import clean_query, compose_query, split_raw_query

    start = perf_counter()
    folds, docs, guides = inputs(args)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.5)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base_sha = file_sha(args.model / "model.safetensors")
    if base_sha != MODEL_SHA:
        raise ValueError("Original BGE weight file differs")
    out, spent = [], []
    for fold, (snapshot, rows) in folds.items():
        fold_start = perf_counter()
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, local_files_only=True).eval()
        saved = args.snapshots / fold / "results/ce_ft/crossfit/epoch1-trainable.safetensors"
        actual = restore_snapshot(model, base_sha, saved)
        if any(actual[k] != v for k, v in snapshot.items()):
            raise ValueError(f"Fold checkpoint changed for {fold}")
        model.to(device="cuda", dtype=torch.float16)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        cache = {}
        calls = tokens = batches = 0
        scoring_seconds = 0.0
        for n, (row, question, novel, archive) in enumerate(rows, 1):
            domain, qid = row["domain"], row["qid"]
            title, body = (clean_query(text) for text in split_raw_query(question))
            query = compose_query(title, body, "full", 0)
            query_terms = terms(query)
            query = tokenizer.decode(tokenizer(query, add_special_tokens=False, truncation=True,
                                               max_length=RECIPE["q_tokens"])["input_ids"])
            actions = [a for text in guides[domain][qid][0] if len(a := terms(text)) >= 2]
            proposed, payload = {}, {}
            width = RECIPE["window"]
            for d in novel:
                if (domain, d) not in cache:
                    cache[domain, d] = tokenizer(docs[domain][d], add_special_tokens=False)["input_ids"]
                ids = cache[domain, d]
                starts = evidence_starts(tokenizer, ids, query_terms, actions, terms)
                proposed[d] = starts
                payload.update({(d, i): tokenizer.decode(ids[i:i+width]) for i in sorted(set(starts.values())) if i})

            updated = {}
            tick = perf_counter()
            with torch.inference_mode():
                entries = list(payload.items())
                for offset in range(0, len(entries), RECIPE["batch"]):
                    batch = entries[offset:offset + RECIPE["batch"]]
                    encoded = tokenizer([query]*len(batch), [text for _, text in batch], padding=True,
                                        truncation=True, max_length=RECIPE["max_length"], return_tensors="pt")
                    lengths = encoded["attention_mask"].sum(1).tolist()
                    logits = model(**encoded.to("cuda")).logits.view(-1).float().cpu().tolist()
                    updated.update({k: (score, count) for (k, _), score, count
                                    in zip(batch, logits, lengths, strict=True)})
                    calls += len(batch)
                    tokens += sum(lengths)
                    batches += 1
            scoring_seconds += perf_counter() - tick
            old_scores = {d: val["score"] for d, val in archive.items()}
            ranking, prompt_tokens = {}, {}
            for view in VIEWS:
                values = {d: updated[d, p[view]] for d, p in proposed.items() if p[view]}
                scores = old_scores | {d: x[0] for d, x in values.items()}
                ranking[view] = order_pool(row["candidates"], scores, row["source_ranks"], row["original"])
                prompt_tokens[view] = sum(values[d][1] if d in values else archive[d]["input_tokens"]
                                          for d in row["candidates"])
            out.append({k: row[k] for k in ("domain", "qid", "component", "original", "candidates")} |
                       dict(novel_windows=proposed, ranking=ranking, prompt_tokens=prompt_tokens))
            if n % 50 == 0 or n == len(rows):
                print(fold, n, "/", len(rows), "new windows", calls, flush=True)
        spent.append(dict(fold=fold, model_inputs=calls, input_tokens=tokens, forward_batches=batches,
                          scoring_seconds=scoring_seconds, wall_seconds=perf_counter()-fold_start,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        del model
        torch.cuda.empty_cache()
    save(args.output, dict(rows=out, rows_sha256=digest(out), source_sha256=file_sha(args.source),
                          retrieval_sha256=file_sha(args.retrieval), gpu=torch.cuda.get_device_name(),
                          folds=spent, end_to_end_seconds=perf_counter()-start, paid_api_calls=0))



def promotion_visibility(args):
    """Force one new document to first by CE, keeping every other CE comparison."""
    bank = load(args.source)
    rows = []
    for fold in FOLDS:
        reference = bank["runs"][fold]
        path = args.work / f"{fold}-measured.private.json.gz"
        if file_sha(path) != reference["measurement_sha256"]:
            raise ValueError("The source-rank measure changed")
        rankings = load(path)["rows"]
        for source, measured in zip(reference["rows"], rankings, strict=True):
            if any(source[k] != measured[k] for k in ("domain", "qid")):
                raise ValueError("Mismatched source-score rows")
            pool, base = source["candidates"], source["original"]
            novel = set(pool) - set(base)
            scores = {d: item["score"] for d,item in zip(measured["docs"], measured["documents"], strict=True)}
            forced_score = max(scores.values()) + 1.0
            attainable = {method: [] for method in METHODS}
            for doc in sorted(novel):
                top = order_pool(pool, scores | {doc:forced_score}, source["source_ranks"], base)
                for method in METHODS:
                    if doc in top[method]:
                        attainable[method].append(doc)
            rows.append(dict(domain=source["domain"], qid=source["qid"], possible=attainable))
    save(args.output, dict(rows=rows, rows_sha256=digest(rows), source_sha256=file_sha(args.source)))
    print("Novel-document single promotion visibility",
          {m: sum(len(r["possible"][m]) for r in rows) for m in METHODS}, flush=True)


def score(args):
    predictions = load(args.predictions)
    if digest(predictions["rows"]) != predictions["rows_sha256"]:
        raise ValueError("Frozen predictions changed")
    paths = {r["domain"]: args.data_root/r["domain"]/"qrels_train.txt" for r in predictions["rows"]}
    labels = {d: load_qrels(p) for d, p in paths.items()}
    visibility = load(args.visibility)
    if (visibility["rows_sha256"] != digest(visibility["rows"]) or
            visibility["source_sha256"] != predictions["source_sha256"]):
        raise ValueError("Forced-promotion rows changed")
    groups, rows = defaultdict(list), []
    pairs = (("action", "head"), ("action", "question"), ("question", "head"))
    contrasts = [(a,b,m) for a,b in pairs for m in METHODS]
    names = [f"{a}_vs_{b}/{m}" for a,b,m in contrasts]
    for row, scope in zip(predictions["rows"], visibility["rows"], strict=True):
        domain, qid = row["domain"], row["qid"]
        gold = labels[domain][qid]
        if (domain,qid) != (scope["domain"],scope["qid"]):
            raise ValueError("Mismatched upper-bound promotion roster")
        novelty = set(row["novel_windows"])
        if novelty != set(row["candidates"]) - set(row["original"]):
            raise ValueError("Candidate provenance changed")
        scores = {v: {m: ndcg_at_k(row["ranking"][v][m], gold) for m in METHODS} for v in VIEWS}
        novel_found = {v: {m: len(gold & novelty & set(row["ranking"][v][m])) for m in METHODS}
                       for v in VIEWS}
        changes = {name: movements(row["ranking"][b][m], row["ranking"][a][m], gold)
                   for name, (a,b,m) in zip(names, contrasts, strict=True)}
        groups[domain].append(len(rows))
        rows.append(dict(domain=domain, qid=qid, component=row["component"], scores=scores,
                         novel_in_pool=len(gold & novelty), novel_found=novel_found, changes=changes,
                         promotable={m: len(gold.intersection(scope["possible"][m])) for m in METHODS}))
    deltas = [[r["scores"][a][m] - r["scores"][b][m] for a,b,m in contrasts] for r in rows]
    intervals = paired_intervals(rows, [np.asarray(v) for v in groups.values()], np.asarray(deltas),
                                 list(groups), names, [r["component"] for r in rows])
    macro = {v: {m: mean(mean(rows[i]["scores"][v][m] for i in indices) for indices in groups.values())
                 for m in METHODS} for v in VIEWS}
    novel_found = {v: {m: sum(row["novel_found"][v][m] for row in rows) for m in METHODS} for v in VIEWS}
    save(args.output, dict(rows=rows, macro=macro, intervals=intervals, novel_found=novel_found,
                          promotable={m:sum(r["promotable"][m] for r in rows) for m in METHODS},
                          visibility_sha256=file_sha(args.visibility),
                          label_sha256={d:file_sha(p) for d,p in paths.items()},
                          prediction_sha256=file_sha(args.predictions)))
    print(macro, novel_found, intervals["estimates"]["action_vs_question/ce"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    for name, fn, specific in (
        ("predict", predict, ("source", "retrieval", "work", "snapshots", "model", "data-root")),
        ("visibility", promotion_visibility, ("source", "work")),
        ("score", score, ("predictions", "data-root", "visibility")),
    ):
        p = sub.add_parser(name)
        for flag in (*specific, "output"):
            p.add_argument("--"+flag, type=Path, required=True)
        p.set_defaults(fn=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output destination")
    args.fn(args)


if __name__ == "__main__":
    main()
