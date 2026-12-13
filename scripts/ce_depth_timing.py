"""Measure actual cross-encoder reranking cost at K=50/60/100.

Uses a fixed set of RETECO TRAIN queries and their frozen dense top-100
documents, so the only variable is the number of documents scored.  This is a
wall-clock benchmark on the local GPU, not a replay estimate.
"""

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)["rows"]


def load_text(domain, data_root):
    docs = {}
    with (Path(data_root) / domain / "documents.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            docs[row["id"]] = row["content"]
    queries = {}
    with (Path(data_root) / domain / "examples_train.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            queries[row["id"]] = row["query"]
    return docs, queries


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path,
                    default=Path("results/analysis/candidate_width_p0_full_v2_20261213.json.gz"))
    ap.add_argument("--data", type=Path, default=Path("D:/RETECO/data/track1_tempo"))
    ap.add_argument("--model", type=Path, default=Path("D:/RETECO/models/bge-reranker-v2-m3"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queries", type=int, default=30)
    ap.add_argument("--ks", default="50,60,100")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ks = [int(x) for x in args.ks.split(",")]
    rows = load_rows(args.rows)
    # one query from each domain, then fill round-robin, to avoid a
    # single-domain timing artifact
    by_domain = {}
    for row in rows:
        by_domain.setdefault(row["domain"], []).append(row)
    selected = []
    index = 0
    while len(selected) < args.queries:
        added = False
        for domain in sorted(by_domain):
            if index < len(by_domain[domain]) and len(selected) < args.queries:
                selected.append(by_domain[domain][index])
                added = True
        if not added:
            break
        index += 1

    cache = {}
    pairs = []
    for row in selected:
        domain = row["domain"]
        if domain not in cache:
            cache[domain] = load_text(domain, args.data)
        docs, queries = cache[domain]
        query = queries[row["qid"]]
        doc_ids = row["widths"]["100"]["docs"]
        for doc_id in doc_ids:
            pairs.append((query, docs[doc_id]))
    print(f"selected {len(selected)} queries, {len(pairs)} pairs", flush=True)

    device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True)
        .eval()
        .to(device)
    )

    def one_run(k, pairs_subset):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        tokens = 0
        for i in range(0, len(pairs_subset), args.batch):
            chunk = pairs_subset[i : i + args.batch]
            qs, ds = zip(*chunk)
            enc = tokenizer(
                list(qs), list(ds), padding=True, truncation=True,
                max_length=args.max_length, return_tensors="pt",
            ).to(device)
            tokens += int(enc["attention_mask"].sum())
            with torch.inference_mode():
                model(**enc)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        return seconds, tokens, torch.cuda.max_memory_allocated() / 2**20

    # warm up on the first 32 pairs
    one_run(min(ks), pairs[:32])
    report = {"queries": len(selected), "pairs_per_query": 100, "batch": args.batch,
              "device": torch.cuda.get_device_name(), "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
              "ks": {}}
    for k in ks:
        subset = []
        for qi in range(len(selected)):
            subset.extend(pairs[qi * 100 : qi * 100 + k])
        runs = [one_run(k, subset) for _ in range(args.repeats)]
        seconds = float(np.median([r[0] for r in runs]))
        tokens = int(np.median([r[1] for r in runs]))
        peak = float(np.median([r[2] for r in runs]))
        report["ks"][str(k)] = {
            "pairs": len(subset),
            "tokens": tokens,
            "seconds": seconds,
            "pairs_per_second": len(subset) / seconds,
            "tokens_per_second": tokens / seconds,
            "seconds_per_1000_pairs": 1000.0 * seconds / len(subset),
            "peak_mib": peak,
            "runs": [{"seconds": r[0], "tokens": r[1], "peak_mib": r[2]} for r in runs],
        }
        print(k, report["ks"][str(k)], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
