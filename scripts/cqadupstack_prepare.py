#!/usr/bin/env python3
"""Download and prepare the official BEIR CQADupStack release.

Sources (accessed through the hf-mirror.com mirror of the official BeIR
Hugging Face repositories):
  * corpora/queries: BeIR/cqadupstack
    https://huggingface.co/datasets/BeIR/cqadupstack
  * qrels: BeIR/cqadupstack-qrels
    https://huggingface.co/datasets/BeIR/cqadupstack-qrels

The prepared layout is one directory per domain with BEIR-style files:
  <root>/<domain>/corpus.jsonl
  <root>/<domain>/queries.jsonl
  <root>/<domain>/qrels/test.tsv
  <root>/<domain>.zip   (single root directory, for new_dataset_pipeline.py)

This script downloads data and checks counts only; it never computes or prints
retrieval scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

MIRROR = "https://hf-mirror.com/datasets"
CORPUS_REPO = "BeIR/cqadupstack"
QRELS_REPO = "BeIR/cqadupstack-qrels"
DOMAIN_DOCS = {
    "android": 22998, "english": 40221, "gaming": 45301, "gis": 37637,
    "mathematica": 16705, "physics": 38316, "programmers": 32176,
    "stats": 42269, "tex": 68184, "unix": 47382, "webmasters": 17405,
    "wordpress": 48605,
}
DOMAIN_QUERIES = {
    "android": 699, "english": 1570, "gaming": 1595, "gis": 885,
    "mathematica": 804, "physics": 1039, "programmers": 876, "stats": 652,
    "tex": 2906, "unix": 1072, "webmasters": 506, "wordpress": 541,
}


def download(url: str, path: Path, retries=3):
    """Download with curl -L (follows 307/308 redirects reliably on this mirror)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    tmp = path.with_suffix(path.suffix + ".part")
    last = None
    for attempt in range(retries):
        try:
            cmd = [
                "curl", "-sS", "-L", "--fail", "--connect-timeout", "60",
                "--max-time", "600", "--retry", "2", "--retry-delay", "2",
                "-o", str(tmp), url,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"curl rc={proc.returncode}: {proc.stderr.strip()[:500]}")
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError(f"empty download {url}")
            tmp.replace(path)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"download failed {url}: {last}")


def sha256(path: Path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parquet_to_jsonl(path: Path, out: Path):
    table = pq.read_table(path)
    cols = table.column_names
    if "_id" not in cols or "text" not in cols:
        raise ValueError(f"unexpected parquet columns {cols} at {path}")
    tmp = out.with_suffix(out.suffix + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in table.to_pylist():
            rec = {
                "_id": str(row["_id"]),
                "title": "" if row.get("title") is None else str(row.get("title", "")),
                "text": "" if row.get("text") is None else str(row.get("text", "")),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--domains", default="all")
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep downloaded parquet/tsv raw files under raw/")
    ap.add_argument("--clean-jsonl", action="store_true",
                    help="remove per-domain corpus/queries jsonl after zipping")
    args = ap.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    domains = list(DOMAIN_DOCS) if args.domains == "all" else [d.strip() for d in args.domains.split(",")]
    for d in domains:
        if d not in DOMAIN_DOCS:
            raise SystemExit(f"unknown domain {d}")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "protocol": {
            "source_repo": CORPUS_REPO,
            "qrels_repo": QRELS_REPO,
            "mirror": "https://hf-mirror.com/datasets",
            "expected_total_docs": 457199,
            "expected_total_queries": 13145,
            "note": "Official BEIR CQADupStack 12-domain release; qrels from separate BeIR repo. No retrieval scores computed here.",
        },
        "domains": {},
        "totals": {},
    }
    for d in domains:
        raw = root / "raw" / d if args.keep_raw else root / ".raw" / d
        corpus_pq = raw / "corpus.parquet"
        queries_pq = raw / "queries.parquet"
        qrels_tsv = raw / "test.tsv"
        c_url = (f"{MIRROR}/{CORPUS_REPO}/resolve/main/{d}/corpus/"
                 "corpus-00000-of-00001.parquet")
        q_url = (f"{MIRROR}/{CORPUS_REPO}/resolve/main/{d}/queries/"
                 "queries-00000-of-00001.parquet")
        r_url = f"{MIRROR}/{QRELS_REPO}/resolve/main/{d}/test.tsv"
        download(c_url, corpus_pq)
        download(q_url, queries_pq)
        download(r_url, qrels_tsv)
        dom = root / d
        (dom / "qrels").mkdir(parents=True, exist_ok=True)
        parquet_to_jsonl(corpus_pq, dom / "corpus.jsonl")
        parquet_to_jsonl(queries_pq, dom / "queries.jsonl")
        shutil.copyfile(qrels_tsv, dom / "qrels" / "test.tsv")
        ndocs = sum(1 for _ in open(dom / "corpus.jsonl", encoding="utf-8"))
        nqids = sum(1 for _ in open(dom / "queries.jsonl", encoding="utf-8"))
        nqrels = sum(1 for _ in open(dom / "qrels" / "test.tsv", encoding="utf-8")) - 1
        if ndocs != DOMAIN_DOCS[d] or nqids != DOMAIN_QUERIES[d]:
            raise SystemExit(f"{d}: counts {ndocs}/{nqids} expected {DOMAIN_DOCS[d]}/{DOMAIN_QUERIES[d]}")
        zpath = root / f"{d}.zip"
        if not zpath.exists():
            tmpz = zpath.with_suffix(".zip.part")
            with zipfile.ZipFile(tmpz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv"):
                    zf.write(dom / rel, f"{d}/{rel}")
            tmpz.replace(zpath)
        manifest["domains"][d] = {
            "docs": ndocs, "queries": nqids, "qrels_rows": nqrels,
            "corpus_jsonl_bytes": (dom / "corpus.jsonl").stat().st_size,
            "corpus_sha256": sha256(dom / "corpus.jsonl"),
            "queries_sha256": sha256(dom / "queries.jsonl"),
            "qrels_sha256": sha256(dom / "qrels" / "test.tsv"),
            "zip_sha256": sha256(zpath),
            "source": {"corpus": c_url, "queries": q_url, "qrels": r_url},
        }
        if args.clean_jsonl:
            for rel in ("corpus.jsonl", "queries.jsonl"):
                (dom / rel).unlink(missing_ok=True)
        if not args.keep_raw:
            shutil.rmtree(raw, ignore_errors=True)
        manifest["totals"] = {
            "domains": len(manifest["domains"]),
            "docs": sum(v["docs"] for v in manifest["domains"].values()),
            "queries": sum(v["queries"] for v in manifest["domains"].values()),
            "qrels_rows": sum(v["qrels_rows"] for v in manifest["domains"].values()),
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(f"prepared {d}: docs={ndocs} queries={nqids} qrels={nqrels} "
              f"totals={manifest['totals']}", flush=True)
    if set(manifest["domains"]) == set(DOMAIN_DOCS):
        if manifest["totals"]["docs"] != 457199 or manifest["totals"]["queries"] != 13145:
            raise SystemExit(f"unexpected totals {manifest['totals']}")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print("wrote", manifest_path)


if __name__ == "__main__":
    main()
