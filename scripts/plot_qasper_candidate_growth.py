"""Render the independent QASPER size and composition comparison as a vector figure."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parents[1] / 'results/analysis'
DEPTHS = (32, 128, 512, 2048, 8192)
PALETTES = (('broad', '#125A92', 'o', 'Broad sample'), ('topical', '#983D15', 's', 'Topical neighbors'))


def draw(path, destination):
    with gzip.open(path, 'rt', encoding='utf8') as handle:
        result = json.load(handle)
    positions = np.arange(7)
    frozen, _ = result['means']
    estimates = result['paired']['estimates']
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelsize': 9, 'axes.titlesize': 9, 'svg.hashsalt': 'reteco-qasper-growth'}):
        fig, (gain, evidence) = plt.subplots(2, 1, sharex=True, figsize=(6.7, 4.7), layout='constrained')
        for mode, color, marker, label in PALETTES:
            keys = ['source', *(f'{mode}_{n}' for n in DEPTHS), 'global']
            means = np.array([estimates[k]['point'] for k in keys])
            ci = np.array([estimates[k]['shared_support_ci95'] for k in keys])
            indices = [result['cells'].index(k) for k in keys]
            gain.plot(positions, means, color=color, marker=marker, markersize=4, label=label)
            gain.fill_between(positions, ci[:, 0], ci[:, 1], color=color, alpha=.13, linewidth=0)
            evidence.plot(positions, [frozen[i][2] for i in indices], color=color, marker=marker, markersize=4)
        gain.axhline(0, color='#404854', linewidth=.8)
        for panel in (gain, evidence):
            panel.axvline(3, color='#8594A3', linewidth=.8, linestyle=':')
            panel.grid(axis='y', linewidth=.5, alpha=.33)
            panel.set_axisbelow(True)
        gain.set_title('A  Adaptation gain on the same questions', loc='left', fontweight='bold')
        gain.set_ylabel('Δ nDCG@10')
        gain.legend(loc='upper right', frameon=False)
        evidence.set_title('B  Source-paper retention with frozen mxbai', loc='left', fontweight='bold')
        evidence.set_ylabel('Share of the top ten')
        evidence.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        evidence.set_ylim(0, 1.04)
        evidence.set_xticks(positions, ['0', '32', '128', '512', '2,048', '8,192', 'Full collection'])
        evidence.set_xlabel('Additional paragraphs beyond the source paper')
        if destination.suffix.lower() == '.svg':
            fig.savefig(destination, metadata={'Date': None, 'Title': 'QASPER candidate growth and source retention'})
            svg = destination.read_text(encoding='utf8')
            destination.write_text('\n'.join(line.rstrip() for line in svg.splitlines()) + '\n', encoding='utf8')
        else:
            fig.savefig(destination, dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=RESULTS / 'qasper_candidate_growth_results_20261205.json.gz')
    parser.add_argument('--output', type=Path, default=RESULTS / 'qasper_candidate_growth_20261205.svg')
    args = parser.parse_args()
    draw(args.input, args.output)
