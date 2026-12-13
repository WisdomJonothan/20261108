"""Render Markdown tables for the external depth/calibration and stability report."""
import json
from pathlib import Path


def fmt(x, n=5):
    return "—" if x is None else f"{x:.{n}f}"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def ci(c):
    return f"[{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]"


def main():
    root = Path(".")
    ext = json.loads((root / "results/analysis/external_depth_analysis_combined_20261213.json").read_text())
    timing = json.loads((root / "results/analysis/ce_depth_timing_3090_20261213.json").read_text())
    sem = json.loads((root / "results/analysis/semeval_stability_audit_20261213.json").read_text())
    head = json.loads((root / "results/analysis/headroom_diagnostic_20261213.json").read_text())
    lines = ["# Generated external-validation tables", "",
             "Source: `results/analysis/external_depth_analysis_combined_20261213.json`, "
             "`results/analysis/ce_depth_timing_3090_20261213.json`, "
             "`results/analysis/semeval_stability_audit_20261213.json`, "
             "`results/analysis/headroom_diagnostic_20261213.json`.", ""]

    lines += ["## BEIR depth curves", "",
              "| Dataset | Queries | K | Dense | BGE only | Equal z | Global CV | RETECO λ transfer |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in ("scifact", "nfcorpus"):
        d = ext["datasets"][name]
        for k in ("30", "50", "60", "75", "100"):
            c = d["curves"][k]
            lines.append(f"| {name} | {d['queries']} | {k} | {fmt(c['dense_only'])} | "
                         f"{fmt(c['bge_only'])} | {fmt(c['equal_z'])} | {fmt(c['global_cv'])} | "
                         f"{fmt(c['retreco_transfer'])} |")
    lines += ["", "## Paired changes vs equal-z", "",
              "| Dataset | K | CV − equal | 95% CI | RETECO λ − equal | 95% CI |",
              "|---|---:|---:|---|---:|---|"]
    for name in ("scifact", "nfcorpus"):
        d = ext["datasets"][name]
        for k in ("30", "50", "60", "75", "100"):
            c = d["curves"][k]
            lines.append(f"| {name} | {k} | {c['cv_vs_equal']['delta']:+.5f} | {ci(c['cv_vs_equal'])} | "
                         f"{c['transfer_vs_equal']['delta']:+.5f} | {ci(c['transfer_vs_equal'])} |")
    lines += ["", "## Depth and normalization", "",
              "| Dataset | Equal K30 | Equal K100 | Depth Δ | 95% CI | Fixed-ref K30 | Fixed-ref Δ |",
              "|---|---:|---:|---:|---|---:|---:|"]
    for name in ("scifact", "nfcorpus"):
        d = ext["datasets"][name]
        c30, c100 = d["curves"]["30"], d["curves"]["100"]
        dec = d["decomposition_k30_fixed"]
        lines.append(f"| {name} | {fmt(c30['equal_z'])} | {fmt(c100['equal_z'])} | "
                     f"{d['depth_30_to_100_equal']:+.5f} | {ci(c100['depth_vs_30_equal'])} | "
                     f"{fmt(c30['fixed_ref_30'])} | {dec['fixed_ref_gain']:+.5f} |")
    lines += ["", "## Headroom diagnostic (true depth oracle over retrieved pool)", "",
              "| Dataset | Queries | Depth oracle K30 | Depth oracle K100 | Depth oracle Δ | Recall K30 (domain macro) | Recall K100 (domain macro) | Deep relevant share | BGE Δ | Fusion Δ | Fusion capture |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label in (("reteco", "RETECO TRAIN"), ("scifact", "SciFact"), ("nfcorpus", "NFCorpus")):
        d = head[key]
        lines.append(f"| {label} | {d['queries']} | {fmt(d['oracle30'])} | {fmt(d['oracle100'])} | "
                     f"{d['oracle_headroom']:+.5f} | {fmt(d['recall30'], 4)} | {fmt(d['recall100'], 4)} | "
                     f"{pct(d['deep_relevant_share'])} | {d['bge_gain']:+.5f} | {d['fusion_gain']:+.5f} | "
                     f"{pct(d['capture_fraction'])} |")
    lines += ["", "## RTX 3090 reranker cost (30 RETECO queries, batch 16)", "",
              "| K | Pairs | Tokens | Median seconds | s / query | s / 1000 pairs | Relative time | Tokens / query | Peak MiB |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    k100 = timing["ks"]["100"]["seconds"]
    for k in ("50", "60", "100"):
        t = timing["ks"][k]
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


if __name__ == "__main__":
    main()
