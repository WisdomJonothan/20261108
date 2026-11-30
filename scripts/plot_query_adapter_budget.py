"""Plot the complete registered optimization budget curve with paired intervals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--summary', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    data = json.loads(args.summary.read_text(encoding='utf-8'))
    panels = (('242', 'RETECO 242 questions / 13 domains'),
              ('191', 'RETECO 191 questions / 8 domains'),
              ('musique', 'Fresh MuSiQue 96 / 3 hop strata'),
              ('multihop_news', 'Fresh temporal news 32'))
    fig, axes = plt.subplots(4, 2, figsize=(10, 10), sharex=True, constrained_layout=True)
    for row, (name, label) in enumerate(panels):
        panel = data['panels'][name]
        for col, (metric, title) in enumerate((('ndcg10', 'Change in nDCG@10'), ('recall100', 'Change in Recall@100'))):
            ax = axes[row, col]
            ax.axhline(0, color='#777777', linewidth=.8, linestyle='--')
            for objective, color, offset in (('pooled', '#0072B2', -.12), ('steps', '#D55E00', .12)):
                effects = [panel['effects'][metric][f'{objective}_e{e}_vs_frozen'] for e in (2, 8, 16)]
                values = np.array([v['point'] for v in effects])
                bounds = np.array([v['ci95'] for v in effects])
                ax.errorbar(np.array([2, 8, 16])+offset, values,
                            yerr=np.column_stack((values-bounds[:, 0], bounds[:, 1]-values)).T,
                            color=color, marker='o', markersize=4, linewidth=1.2, capsize=3, label=objective)
            ax.set_title(label, fontsize=9, loc='left')
            ax.set_ylabel(title, fontsize=9)
            ax.set_xticks([2, 8, 16])
            ax.grid(axis='y', alpha=.18)
            ax.spines[['top','right']].set_visible(False)
            if row == 3:
                ax.set_xlabel('Training epochs')
    axes[0, 0].legend(frameon=False, ncols=2)
    fig.suptitle('Fixed document vectors: head ranking and evidence availability\n'
                 'Paired 95% intervals; native diagnostics and independent transfer shown separately', fontsize=11)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('svg', 'png'):
        target = args.output.with_suffix('.'+extension)
        if target.exists():
            raise ValueError('Use fresh plot outputs')
        fig.savefig(target, dpi=180, metadata={'Creator': 'RETECO registered budget study'})
    print('Saved complete budget figure', args.output, flush=True)


if __name__ == '__main__':
    main()
