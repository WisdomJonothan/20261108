"""Plot the full registered training comparison on the three assessed panels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_query_seed_stability import save_figure


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('summary','native','output-dir'):cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args();summary=json.loads(args.summary.read_text(encoding='utf-8'));native=json.loads(args.native.read_text(encoding='utf-8'))
    models=('pooled','positive_guard','kl_guard','dense_ndcg_guard','fusion_ndcg_guard')
    labels=('Ordinary pooled','Positive protection','KL protection','Dense nDCG + KL','Fused nDCG + KL')
    matplotlib.rcParams['svg.hashsalt']='RETECO-fusion-query-20261130'
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.5),sharey=True,constrained_layout=True)
    panels=[('RETECO train-side / 450\nquery-domain exclusion',native['effects']['ndcg10']),
            ('Assessed MuSiQue / 96',summary['panels']['musique']['effects']),
            ('Assessed temporal news / 32',summary['panels']['multihop_news']['effects'])]
    for ax,(title,effects) in zip(axes,panels):
        for y,model in enumerate(models):
            e=effects[model+'__standard_vs_frozen'];low,high=e['joint_seed_source_ci95'];point=e['point']
            ax.errorbar(point,y,xerr=[[max(0,point-low)],[max(0,high-point)]],fmt='o',color='#D55E00' if model=='fusion_ndcg_guard' else '#0072B2',capsize=3,markersize=5)
            ax.scatter(e['per_seed'],y+np.array([-.08,0,.08]),c='#666666',s=13,zorder=4,alpha=.65)
        ax.axvline(0,color='#777777',linestyle='--',linewidth=.8)
        ax.set_title(title,loc='left',fontsize=10);ax.set_xlabel('nDCG@10 change from frozen fusion')
        ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(models)),labels);axes[0].invert_yaxis()
    fig.suptitle('Same candidates and CE: three training seeds, all fixed objectives\nIntervals: joint seed/source 95%; small grey dots: individual seeds',fontsize=11)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for ext in ('svg','png'):save_figure(fig,args.output_dir/f'query_fusion_objectives_20261130.{ext}')
    print('Saved objective comparison',args.output_dir)


if __name__=='__main__':main()
