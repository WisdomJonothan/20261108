"""Render Markdown tables for the external depth/calibration report.

Reads the official-gain depth caches directly, recomputes the depth curves and
the 2x2 availability / normalisation decomposition, and writes both a canonical
JSON summary and the Markdown tables. No old exponential-gain artifact is used.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_metrics import ndcg_at_10  # noqa: E402
from external_depth_analysis import (  # noqa: E402
    RETECO_LAMBDA,
    bge_curve,
    bootstrap,
    curve,
    fusion_abcd,
    fusion_lambda,
    mean,
    rank,
)

KS = [30, 50, 60, 75, 100]
DATASETS = [("scifact", "SciFact"), ("nfcorpus", "NFCorpus")]


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def fmt(x, n=5):
    return "—" if x is None else f"{x:.{n}f}"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def ci(c):
    return f"[{c[0]:+.5f}, {c[1]:+.5f}]"


def dense_curve(row, k):
    dense = np.asarray(row["dense"], dtype=float)[:k]
    ranking = [row["docs"][i] for i in rank(dense)]
    return ndcg_at_10(ranking, row["rel"])


def curves(rows, score_key):
    out = {}
    for k in KS:
        eq = [curve(r, r[score_key], k) for r in rows]
        bge = [bge_curve(r, r[score_key], k) for r in rows]
        fixed100 = [curve(r, r[score_key], k, ref=100) for r in rows]
        fixed30 = [curve(r, r[score_key], k, ref=30) for r in rows]
        transfer = [fusion_lambda(r, r[score_key], k, RETECO_LAMBDA[k]) for r in rows]
        out[str(k)] = {
            "dense_only": mean([dense_curve(r, k) for r in rows]),
            "bge_only": mean(bge),
            "equal_z": mean(eq),
            "fixed_ref_30": mean(fixed30),
            "fixed_ref_100": mean(fixed100),
            "retreco_transfer": mean(transfer),
            "depth_vs_30_equal": {
                "delta": mean([eq[i] - curve(rows[i], rows[i][score_key], 30) for i in range(len(rows))]),
                "ci95": bootstrap([eq[i] - curve(rows[i], rows[i][score_key], 30) for i in range(len(rows))]),
            },
        }
    return out


def abcd(rows, score_key):
    values = {x: [] for x in "ABCD"}
    for row in rows:
        cell = fusion_abcd(row, row[score_key])
        for x in "ABCD":
            values[x].append(cell[x])
    means = {x: mean(values[x]) for x in "ABCD"}
    scale = [(values["B"][i] - values["A"][i] + values["D"][i] - values["C"][i]) / 2 for i in range(len(rows))]
    cand = [(values["C"][i] - values["A"][i] + values["D"][i] - values["B"][i]) / 2 for i in range(len(rows))]
    net = [values["D"][i] - values["A"][i] for i in range(len(rows))]
    return {
        "A": means["A"], "B": means["B"], "C": means["C"], "D": means["D"],
        "scale": mean(scale), "scale_ci95": bootstrap(scale),
        "candidates": mean(cand), "candidates_ci95": bootstrap(cand),
        "net": mean(net), "net_ci95": bootstrap(net),
    }


def main():
    root = Path(".")
    timing = json.loads((root / "results/analysis/ce_depth_timing_3090_20261213.json").read_text())
    sem = json.loads((root / "results/analysis/semeval_stability_audit_20261213.json").read_text())
    head = json.loads((root / "results/analysis/headroom_diagnostic_20261213.json").read_text())
    fiqa_path = root / "results/analysis/fiqa_official_analysis_20261213.json"
    fiqa = json.loads(fiqa_path.read_text()) if fiqa_path.exists() else None
    bm25_path = root / "results/analysis/bm25_depth_analysis_v5_20261213.json"
    if not bm25_path.exists():
        bm25_path = root / "results/analysis/bm25_depth_analysis_all_v3_20261213.json"
    bm25 = json.loads(bm25_path.read_text()) if bm25_path.exists() else None
    qwen = {}
    qwen_bm25 = {}
    for key in ("scifact", "nfcorpus", "fiqa"):
        path = root / f"results/analysis/qwen_{key}_analysis_20261213.json"
        if path.exists():
            qwen[key] = json.loads(path.read_text())
        path = root / f"results/analysis/qwen_bm25_{key}_analysis_20261213.json"
        if path.exists():
            qwen_bm25[key] = json.loads(path.read_text())

    summary = {"metric": "trec_eval ndcg_cut_10 with linear qrels grades", "datasets": {}}
    for key, label in DATASETS:
        public = load(root / f"results/analysis/{key}_official_depth_20261213.json.gz")
        tuned = load(root / f"results/analysis/{key}_tuned_bge_official_20261213.json.gz")
        by_qid = {str(r["qid"]): r for r in tuned["rows"]}
        rows = []
        for row in public["rows"]:
            other = by_qid[str(row["qid"])]
            if other["docs"] != row["docs"]:
                raise SystemExit(f"candidate mismatch: {key} {row['qid']}")
            rows.append({**row, "tuned_bge": other["bge"]})
        public_curves = curves(rows, "bge")
        tuned_curves = curves(rows, "tuned_bge")
        diffs = {}
        for k in KS:
            d = [curve(r, r["tuned_bge"], k) - curve(r, r["bge"], k) for r in rows]
            diffs[str(k)] = {"delta": mean(d), "ci95": bootstrap(d)}
        summary["datasets"][key] = {
            "label": label,
            "queries": len(rows),
            "public": {"curves": public_curves, "abcd": abcd(rows, "bge")},
            "tuned": {"curves": tuned_curves, "abcd": abcd(rows, "tuned_bge"),
                      "snapshot_sha256": tuned.get("snapshot_sha256")},
            "tuned_minus_public": diffs,
        }
    summary["timing"] = timing
    summary["headroom"] = head
    summary["semeval"] = sem
    if fiqa is not None:
        summary["fiqa"] = fiqa
    (root / "results/analysis/external_official_summary_20261213.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = ["# Generated external-validation tables", "",
             "Source: canonical official-gain caches "
             "`results/analysis/{scifact,nfcorpus}_official_depth_20261213.json.gz` and "
             "`{scifact,nfcorpus}_tuned_bge_official_20261213.json.gz`; FiQA from "
             "`results/analysis/fiqa_official_analysis_20261213.json`; model-pair rows from "
             "`results/analysis/bm25_depth_analysis_v5_20261213.json`, the three "
             "`qwen_*_analysis_20261213.json` files, and the three "
             "`qwen_bm25_*_analysis_20261213.json` files; recomputed by "
             "`scripts/render_external_tables.py`.", ""]

    lines += ["## Public BGE depth curves", "",
              "| Dataset | Queries | K | Dense (score order) | BGE only | Equal z | Fixed-ref100 | RETECO λ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in DATASETS:
        d = summary["datasets"][key]
        for k in KS:
            c = d["public"]["curves"][str(k)]
            lines.append(f"| {label} | {d['queries']} | {k} | {fmt(c['dense_only'])} | "
                         f"{fmt(c['bge_only'])} | {fmt(c['equal_z'])} | {fmt(c['fixed_ref_100'])} | "
                         f"{fmt(c['retreco_transfer'])} |")

    lines += ["", "## Tuned BGE depth curves", "",
              "| Dataset | K | BGE only | Equal z | Fixed-ref100 |",
              "|---|---:|---:|---:|---:|"]
    for key, label in DATASETS:
        d = summary["datasets"][key]
        for k in KS:
            c = d["tuned"]["curves"][str(k)]
            lines.append(f"| {label} | {k} | {fmt(c['bge_only'])} | {fmt(c['equal_z'])} | "
                         f"{fmt(c['fixed_ref_100'])} |")

    lines += ["", "## Tuned − public paired change", "",
              "| Dataset | K | Δ equal-z | 95% CI |",
              "|---|---:|---:|---|"]
    for key, label in DATASETS:
        d = summary["datasets"][key]
        for k in KS:
            x = d["tuned_minus_public"][str(k)]
            lines.append(f"| {label} | {k} | {x['delta']:+.5f} | {ci(x['ci95'])} |")

    lines += ["", "## Availability / normalisation (2×2, average effects)", "",
              "| Dataset | Checkpoint | A 30/30 | B 30/100 | C 100/30 | D 100/100 | Scale | Candidate | Net |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in DATASETS:
        d = summary["datasets"][key]
        for arm in ("public", "tuned"):
            x = d[arm]["abcd"]
            lines.append(f"| {label} | {arm} | {fmt(x['A'])} | {fmt(x['B'])} | {fmt(x['C'])} | {fmt(x['D'])} | "
                         f"{x['scale']:+.5f} | {x['candidates']:+.5f} | {x['net']:+.5f} |")

    lines += ["", "## Headroom diagnostic (official gain)", "",
              "| Dataset | Queries | Oracle K30 | Oracle K100 | Recall K30 | Recall K100 | Deep relevant share | BGE Δ | Fusion Δ | Fusion capture |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("reteco", "RETECO TRAIN"), ("scifact", "SciFact"), ("nfcorpus", "NFCorpus")):
        d = head[key]
        lines.append(f"| {label} | {d['queries']} | {fmt(d['oracle30'])} | {fmt(d['oracle100'])} | "
                     f"{fmt(d['recall30'], 4)} | {fmt(d['recall100'], 4)} | {pct(d['deep_relevant_share'])} | "
                     f"{d['bge_gain']:+.5f} | {d['fusion_gain']:+.5f} | {pct(d['capture_fraction'])} |")
    if fiqa is not None:
        h = fiqa["headroom"]
        lines.append(f"| FiQA | {fiqa['queries']} | {fmt(h['oracle30'])} | {fmt(h['oracle100'])} | "
                     f"{fmt(h['recall30'], 4)} | {fmt(h['recall100'], 4)} | {pct(h['deep_relevant_share'])} | "
                     f"{h['bge_gain']:+.5f} | {h['fusion_gain']:+.5f} | {pct(h['capture'])} |")

    if fiqa is not None:
        means = fiqa["means"]
        eff = fiqa["effects"]
        lines += ["", "## FiQA untouched test (648 queries, binary qrels)", "",
                  "| K | Dense (score order) | BGE only | Equal z |",
                  "|---:|---:|---:|---:|"]
        for k, curve_key in ((30, "curve30"), (50, "curve50"), (60, "curve60"),
                             (75, "curve75"), (100, "curve100")):
            dense = means["dense30"] if k == 30 else (means["dense100"] if k == 100 else None)
            bge = means["bge30"] if k == 30 else (means["bge100"] if k == 100 else None)
            lines.append(f"| {k} | {fmt(dense)} | {fmt(bge)} | {fmt(means[curve_key])} |")
        lines += ["", "| A 30/30 | B 30/100 | C 100/30 | D 100/100 | Scale | Candidate | Total |",
                  "|---:|---:|---:|---:|---:|---:|---:|",
                  f"| {fmt(means['A'])} | {fmt(means['B'])} | {fmt(means['C'])} | {fmt(means['D'])} | "
                  f"{eff['scale']:+.5f} {ci(eff['scale_ci'])} | "
                  f"{eff['candidates']:+.5f} {ci(eff['candidates_ci'])} | "
                  f"{eff['total']:+.5f} {ci(eff['total_ci'])} |", ""]

    if bm25 is not None or qwen or qwen_bm25:
        lines += ["", "## Model-pair transfer (official gain, paired query bootstrap)", "",
                  "| Dataset | First stage | Reranker | A: 30/30 | D: 100/100 | Scale | Candidate | Total |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        labels = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "fiqa": "FiQA"}
        if bm25 is not None:
            for key in ("scifact", "nfcorpus", "fiqa"):
                if key not in bm25["datasets"]:
                    continue
                x = bm25["datasets"][key]["bm25"]
                lines.append(f"| {labels[key]} | BM25 | BGE-M3 | {fmt(x['A'][0])} | {fmt(x['D'][0])} | "
                             f"{x['scale'][0]:+.5f} {ci(x['scale'][1])} | "
                             f"{x['candidates'][0]:+.5f} {ci(x['candidates'][1])} | "
                             f"{x['total'][0]:+.5f} {ci(x['total'][1])} |")
        for key, q in qwen_bm25.items():
            x = q["qwen"]
            lines.append(f"| {labels[key]} | BM25 | Qwen3-Reranker-0.6B | {fmt(x['A'][0])} | {fmt(x['D'][0])} | "
                         f"{x['scale'][0]:+.5f} {ci(x['scale'][1])} | "
                         f"{x['candidates'][0]:+.5f} {ci(x['candidates'][1])} | "
                         f"{x['total'][0]:+.5f} {ci(x['total'][1])} |")
        for key, q in qwen.items():
            x = q["qwen"]
            lines.append(f"| {labels[key]} | mxbai | Qwen3-Reranker-0.6B | {fmt(x['A'][0])} | {fmt(x['D'][0])} | "
                         f"{x['scale'][0]:+.5f} {ci(x['scale'][1])} | "
                         f"{x['candidates'][0]:+.5f} {ci(x['candidates'][1])} | "
                         f"{x['total'][0]:+.5f} {ci(x['total'][1])} |")
        lines.append("")

    lines += ["", "## RTX 3090 reranker cost (100 RETECO queries, five repeats, batch 8)", "",
              "| K | Pairs | Tokens | Median seconds | s / query | s / 1000 pairs | Relative time | Tokens / query | Peak MiB |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    k100 = timing["ks"]["100"]["seconds"]
    for k in KS:
        t = timing["ks"][str(k)]
        lines.append(f"| {k} | {t['pairs']} | {t['tokens']:,} | {t['seconds']:.2f} | "
                     f"{t['seconds']/timing['queries']:.3f} | {t['seconds_per_1000_pairs']:.1f} | "
                     f"{t['seconds']/k100:.3f}× | {t['tokens']/timing['queries']:,.0f} | {t['peak_mib']:.0f} |")

    lines += ["", "## SemEval frozen-artifact stability", "",
              "| Check | Count / n | Rate | Wilson 95% |",
              "|---|---:|---:|---|"]
    for field, r in sem["rates"].items():
        lines.append(f"| {field} | {r['count']}/{r['n']} | {pct(r['rate'])} | "
                     f"[{r['wilson95'][0]:.3f}, {r['wilson95'][1]:.3f}] |")
    lines += ["", f"- 100-question subset, three reads: byte-identical = **{sem['sample_100']['byte_identical']}**, "
              f"SHA-256 `{sem['sample_100']['sample_sha256']}`.",
              f"- Live repeats: {sem['live_repeats']}; blocker: {sem['live_repeat_blocked']}.",
              "- The 100-question check verifies deterministic artifact replay, not model stability.", ""]

    out = root / "docs/EXTERNAL_TABLES_GENERATED_20261213.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote results/analysis/external_official_summary_20261213.json")


if __name__ == "__main__":
    main()
