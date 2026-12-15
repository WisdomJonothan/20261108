#!/usr/bin/env python3
"""Replay the cached fusion training, then optionally repair and re-evaluate M2."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
RESULTS = ROOT / "results" / "analysis"
DOMAINS = ("fiqa", "nfcorpus", "scifact")


def require_close(actual, expected, label):
    if not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"{label}: {actual} vs {expected}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="a NEW run directory")
    parser.add_argument("--data", type=Path, help="parent of extracted fiqa, nfcorpus and scifact")
    parser.add_argument("--scores", type=Path, help="directory of archived m2_scores_*.json.gz")
    parser.add_argument("--skip-fit", action="store_true", help="run just the M2 repair on a Python-only host")
    args = parser.parse_args()
    if bool(args.data) != bool(args.scores) or (args.skip_fit and not args.scores):
        parser.error("M2 requires both --data and --scores")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

    def run(script, *argv):
        subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, argv)],
                       cwd=ROOT, env=env, check=True)

    if not args.skip_fit:
        with (out / "fusion.json").open("xb") as f:
            subprocess.run(["node", str(SCRIPTS / "phase4_fusion.cjs")], cwd=ROOT,
                           stdout=f, env=env, check=True)
        result = json.loads((out / "fusion.json").read_bytes())
        reference = json.loads((RESULTS / "phase4_cached_fusion.json").read_bytes())
        if result["audit"]["values"] != 6355 or set(result["fits"]) != set(reference["fits"]):
            raise ValueError("incomplete replay")
        for key, target in reference["metrics"].items():
            require_close(result["metrics"][key], target, key)
        for key, target in reference["fits"].items():
            for a, b in zip(result["fits"][key]["w"], target["w"], strict=True):
                require_close(a, b, key)
        print("Verified 12 fits and cached metrics", flush=True)
    if args.scores:
        signed = json.loads((RESULTS / "third_phase_signatures_20261216.json").read_bytes())
        for ds in DOMAINS:
            data = args.data.resolve() / ds
            qrels = data / "qrels" / "test.tsv"
            env["RETECO_QRELS_" + ds.upper()] = str(qrels)
            src = args.scores.resolve() / f"m2_scores_{ds}.json.gz"
            sha = signed["local_caches"]["m2_scores/" + src.name]["sha256"]
            if hashlib.sha256(src.read_bytes()).hexdigest() != sha:
                raise ValueError(f"{ds}: cache differs from the historical input")
            for p in (qrels, data / "corpus.jsonl", data / "queries.jsonl"):
                if not p.is_file():
                    raise FileNotFoundError(p)
        run("test_m2_protocol_controls.py")
        for ds in DOMAINS:
            name = f"m2_scores_{ds}.json.gz"
            run("repair_m2_scores.py", "--data", args.data.resolve() / ds,
                "--scores", args.scores.resolve() / name, "--out", out / name)
        corrected = out / "m2_repaired.json.gz"
        run("m2_protocol_controls.py", "--evaluate", "--scores-dir", out, "--out", corrected)
        run("test_m2_protocol_controls.py", "--artifact", corrected)
        with gzip.open(corrected, "rt", encoding="utf-8") as f:
            controls = json.load(f)
        for p in "ABCD":
            cell = controls["macro"][p]
            print(p, "two-stage minus two-way", cell["two_stage_k15"]["macro"] -
                  cell["two_way_rrf_k15"]["macro"])
    (out / "completed.json").write_text(json.dumps({"fit": not args.skip_fit,
        "repaired_m2": bool(args.scores)}), encoding="utf-8")


if __name__ == "__main__":
    main()
