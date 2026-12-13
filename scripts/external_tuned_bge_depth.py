"""Score a frozen BEIR top-100 pool with the RETECO-fold BGE checkpoint.

The dense scores and candidate pool come from a completed public-BGE report
(``--dense-report``), so the only difference between the public and tuned arms
is the cross-encoder checkpoint.  Documents are split with the canonical
250/192 window recipe, capped at three windows and pooled by max, matching the
RETECO cross-fit inference recipe as closely as the shorter BEIR queries allow.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from crossfit_snapshot import restore_snapshot, weight_file_sha
from run_chunk_rerank import windows_of


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--dense-report", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--trainable-snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--single-window", action="store_true",
                    help="Match the public-BGE recipe: one 512-token pair, no chunking")
    ap.add_argument("--max-windows", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-queries", type=int, default=0)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit("Use a fresh output")

    torch.manual_seed(13)
    np.random.seed(13)
    device = torch.device(args.device)
    report = load(args.dense_report)
    rows = report["rows"]
    if args.max_queries:
        rows = rows[: args.max_queries]
    if len(rows) != report["queries"] and not args.max_queries:
        raise SystemExit("dense report rows are incomplete")

    # Corpus text, extracted once from the same zip as the dense report.
    args.work.mkdir(parents=True, exist_ok=True)
    marker = args.work / ".extracted"
    root = args.work / args.zip.stem
    if not marker.exists() or not (root / "corpus.jsonl").exists():
        import zipfile
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(args.work)
        roots = [p for p in args.work.iterdir() if (p / "corpus.jsonl").exists()]
        if len(roots) != 1:
            raise SystemExit(f"expected one corpus under {args.work}")
        root = roots[0]
        marker.write_text("ok\n", encoding="utf-8")
    corpus = {}
    with (root / "corpus.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            d = json.loads(line)
            corpus[str(d["_id"])] = (d.get("title", "") + " " + d.get("text", "")).strip()
    queries = {}
    with (root / "queries.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            q = json.loads(line)
            queries[str(q["_id"])] = q["text"]

    base_hash = weight_file_sha(args.model / "model.safetensors")
    snapshot_info = json.loads(args.trainable_snapshot.with_suffix(".json").read_text())
    assert snapshot_info["base_sha256"] == base_hash
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16
    ).eval()
    restore_snapshot(model, base_hash, args.trainable_snapshot)
    model.to(dtype=torch.float16).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    all_rows = []
    total_windows = total_tokens = 0
    started = time.perf_counter()
    for i, row in enumerate(rows):
        query = queries[str(row["qid"])]
        if not args.single_window:
            query = tokenizer.decode(
                tokenizer(query, add_special_tokens=False, truncation=True,
                          max_length=256)["input_ids"]
            )
        flat, spans = [], []
        per_doc = []
        for doc in row["docs"]:
            text = corpus[doc]
            chunks = [text] if args.single_window else windows_of(tokenizer, text, 250, 192)[: args.max_windows]
            spans.append((doc, len(flat), len(flat) + len(chunks)))
            flat.extend(chunks)
        with torch.inference_mode():
            values = []
            real_tokens = []
            for start in range(0, len(flat), args.batch):
                batch = flat[start:start + args.batch]
                enc = tokenizer(
                    [query] * len(batch), batch, padding=True, truncation=True,
                    max_length=args.max_length, return_tensors="pt"
                )
                real_tokens.extend(enc["attention_mask"].sum(dim=1).tolist())
                enc = {k: v.to(device) for k, v in enc.items()}
                values.extend(model(**enc).logits.view(-1).float().cpu().tolist())
        for doc, start, end in spans:
            per_doc.append({
                "score": float(max(values[start:end])),
                "windows": end - start,
                "input_tokens": int(sum(real_tokens[start:end])),
                "window_scores": values[start:end],
            })
        total_windows += len(flat)
        total_tokens += int(sum(real_tokens))
        all_rows.append({
            "qid": row["qid"], "docs": row["docs"], "dense": row["dense"],
            "bge": [d["score"] for d in per_doc], "documents": per_doc,
            "rel": row["rel"],
        })
        if (i + 1) % 10 == 0 or i + 1 == len(rows):
            print("tuned CE", i + 1, "/", len(rows), "windows", total_windows, flush=True)

    payload = {
        "dataset": report["dataset"],
        "model": str(args.model),
        "snapshot": str(args.trainable_snapshot),
        "snapshot_sha256": snapshot_info["snapshot_sha256"],
        "queries": len(rows),
        "recipe": {
            "q_max_tokens": None if args.single_window else 256,
            "window": None if args.single_window else 250,
            "stride": None if args.single_window else 192,
            "max_windows": 1 if args.single_window else args.max_windows,
            "max_length": args.max_length,
            "pool": "max", "dtype": "float16",
            "single_window": args.single_window,
        },
        "cost": {
            "model_inputs": total_windows,
            "input_tokens": total_tokens,
            "scoring_seconds": time.perf_counter() - started,
            "peak_allocated_mib": (torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else 0.0,
            "peak_reserved_mib": (torch.cuda.max_memory_reserved() / 2**20) if device.type == "cuda" else 0.0,
        },
        "rows": all_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
