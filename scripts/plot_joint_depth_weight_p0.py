"""Plot the P0 joint candidate-depth x fusion-weight surface."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path,
                   default=Path("results/analysis/joint_depth_weight_p0_full_20261213.json.gz"))
    p.add_argument("--output", type=Path,
                   default=Path("results/analysis/joint_depth_weight_p0_heatmap_20261213.png"))
    args = p.parse_args()

    with gzip.open(args.input, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    cells = payload["cells"]
    widths = [int(k) for k in sorted(cells, key=int)]
    grid = np.asarray(payload["meta"]["grid"], dtype=float)
    z = np.asarray([[cells[str(w)]["curve"][f"{g:.2f}"] for w in widths] for g in grid])

    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    im = ax.imshow(z, aspect="auto", origin="lower", cmap="viridis",
                   extent=[-0.5, len(widths) - 0.5, grid[0], grid[-1]])
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels([str(w) for w in widths])
    ax.set_xlabel("BGE-scored candidate depth K")
    ax.set_ylabel("global equal-z fusion weight λ")
    ax.set_title("RETECO TRAIN nDCG@10: depth × fusion weight (1,211 topics)")
    ax.axhline(1.0, color="white", linewidth=0.8, linestyle=":", alpha=0.8)
    for i, w in enumerate(widths):
        best = cells[str(w)]["best_weight"]
        j = int(np.argmin(np.abs(grid - best)))
        ax.scatter(i, grid[j], marker="*", s=90, color="white", edgecolor="black", linewidth=0.4, zorder=3)
        ax.annotate(f"{cells[str(w)]['best_ndcg']:.4f}", (i, grid[j]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7, color="white")
    ax.set_yticks(np.arange(0.0, 3.01, 0.5))
    fig.colorbar(im, ax=ax, label="nDCG@10")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"[plot] wrote {args.output}")

    # Also emit the compact table used in the report.
    lines = [
        "| K | Equal-z | Best λ (in-sample) | Best nDCG@10 | Gain |",
        "|---:|---:|---:|---:|---:|",
    ]
    for w in widths:
        c = cells[str(w)]
        lines.append(f"| {w} | {c['equal_weight']:.5f} | {c['best_weight']:.2f} | "
                     f"{c['best_ndcg']:.5f} | {c['oracle_gain']:+.5f} |")
    table = args.output.with_suffix(".md")
    table.write_text(
        "# Joint depth × fusion weight (RETECO TRAIN, 1,211 topics)\n\n"
        "In-sample λ sweep; the best λ is an oracle, not a deployable estimate.\n\n"
        + "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(f"[plot] wrote {table}")


if __name__ == "__main__":
    main()
