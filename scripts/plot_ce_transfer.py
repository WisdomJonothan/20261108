"""Publication figure for the three matched adapted-query external comparisons."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conditional_residual_retrieval import load


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    bright=load(a.public/'bright_full_pipeline_results_20261202.json.gz')['full']['contrasts']['ce_tuning_with_adapted_queries']
    boundary=load(a.public/'bright_boundary_transfer_20261203.json.gz')['full']['cells']['adapted/fusion']['group_totals']
    multi=load(a.public/'boundary_multihop_replication_results_20261203.json.gz')['datasets']
    estimates=[bright['delta']]
    intervals=[bright['shared_support_component_sensitivity_ci95']]
    inside=[boundary['dense_top10']]
    outside=[boundary['dense_11_to_100']]
    for name in ('musique','multihop_news'):
        m=multi[name]['paired_inference']['estimates']
        estimates.append(m['ndcg10_delta']['point'])
        intervals.append(m['ndcg10_delta']['shared_support_ci95'])
        inside.append(m['dense_top10']['point'])
        outside.append(m['dense_11_to_100']['point'])
    assert np.allclose(np.array(inside)+outside,estimates,rtol=0,atol=1e-12)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','svg.hashsalt':'reteco-ce-transfer'})
    fig,(left,right)=plt.subplots(1,2,figsize=(7.0,2.55),sharey=True)
    y=np.array([2,1,0])
    for ax in (left,right):
        ax.axvline(0,color='#667078',lw=.85,zorder=0)
        ax.grid(axis='x',color='#e1e4e7',linewidth=.5,zorder=0)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#8b959d')
        ax.tick_params(axis='y',length=0)
        ax.set_ylim(-.52,2.5)
    x=np.array(estimates)
    lo,hi=np.array(intervals).T
    left.errorbar(x,y,xerr=np.vstack((x-lo,hi-x)),fmt='o',ms=5,color='#233c58',capsize=3,lw=1.3)
    left.set_yticks(y,['BRIGHT (1,384)','MuSiQue (192)','Temporal news (42)'])
    left.set_title('Change in nDCG@10',loc='left',fontsize=10)
    left.set_xlim(-.05,.022)
    left.set_xticks([-.04,-.02,0,.02])
    left.set_xlabel('Tuned minus zero-shot fusion')
    right.scatter(inside,y+.09,marker='s',s=28,color='#007789',label='Dense ranks 1–10',zorder=3)
    right.scatter(outside,y-.09,marker='D',s=23,facecolors='white',edgecolors='#a64f0b',linewidths=1.4,label='Dense ranks 11–100',zorder=3)
    right.set_xlim(-.025,.019)
    right.set_xticks([-.02,-.01,0,.01])
    right.set_title('Contribution by initial rank',loc='left',fontsize=10)
    right.set_xlabel('Additive nDCG@10 contribution')
    fig.legend(*right.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.6,-.01),ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.20,right=.985,bottom=.32,top=.86,wspace=.23)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,metadata={'Date':None},bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


if __name__=='__main__':
    main()
