"""Plot registered seed effects and the fixed-CE candidate/scoring factorial."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save_figure(fig, path):
    options = {'metadata': {'Date': None}} if path.suffix == '.svg' else {}
    fig.savefig(path, dpi=180, **options)
    if path.suffix == '.svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',
                        encoding='utf-8')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('stability', 'fusion', 'output-dir'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    stability = json.loads(args.stability.read_text(encoding='utf-8'))
    fusion = json.loads(args.fusion.read_text(encoding='utf-8'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams['svg.hashsalt'] = 'RETECO-query-stability-20261130'
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for ax, (name, title) in zip(axes.flat, [('242', 'RETECO 242 / 13 domains'), ('191', 'RETECO 191 / 8 domains'),
                                          ('musique', 'Fresh MuSiQue 96'), ('multihop_news', 'Fresh temporal news 32')]):
        ax.axhline(0, color='#777777', linestyle='--', linewidth=.8)
        for i, metric in enumerate(('ndcg10', 'recall100')):
            e = stability['panels'][name]['effects'][metric]['positive_guard_vs_pooled']
            point = e['point']
            low, high = e['joint_seed_source_ci95']
            ax.errorbar(i, point, yerr=[[max(0, point-low)], [max(0, high-point)]], color='black',
                        marker='o', capsize=4, markersize=5)
            ax.scatter(np.arange(3)*.06+i-.06, e['per_seed'], c=['#0072B2','#D55E00','#009E73'], s=22, zorder=4)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_xticks([0,1], ['nDCG@10', 'Recall@100'])
        ax.set_ylabel('Metric change')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Positive guard versus ordinary adaptation: three training seeds\nBlack: mean and joint seed/source 95% interval; colors: individual seeds', fontsize=10)
    for ext in ('svg','png'):
        save_figure(fig, args.output_dir/f'query_seed_stability_20261130.{ext}')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, dataset in zip(axes, ('musique','multihop_news')):
        ax.axhline(0, color='#777777', linestyle='--', linewidth=.8)
        for model, color, offset in (('pooled','#777777',-.12), ('positive_guard','#0072B2',0), ('kl_guard','#D55E00',.12)):
            values = [fusion['panels'][dataset]['effects'][model+'_'+cell+'_vs_frozen']
                      for cell in ('score_only','candidate_only','joint')]
            points = np.array([e['point'] for e in values])
            intervals = np.array([e['joint_seed_source_ci95'] for e in values])
            ax.errorbar(np.arange(3)+offset, points,
                        yerr=np.maximum(0,np.stack((points-intervals[:,0],intervals[:,1]-points))),
                        marker='o', color=color, capsize=3, label=model)
        ax.set_xticks([0,1,2], ['Scores only\n2 query encodings','Candidates only\n2 query encodings','Joint\n1 query encoding'])
        ax.set_title('Fresh MuSiQue 96' if dataset=='musique' else 'Fresh temporal news 32', loc='left')
        ax.set_ylabel('Fused nDCG change from frozen pipeline')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Fixed CE, 100 documents per deployed arm\nThree seeds; joint seed/source 95% intervals', fontsize=11)
    for ext in ('svg','png'):
        save_figure(fig, args.output_dir/f'query_fusion_factorial_20261130.{ext}')
    print('Saved stability and fusion figures', args.output_dir, flush=True)


if __name__ == '__main__':
    main()
