"""Render the native held-evidence result and the four step-coverage states."""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO=Path(__file__).resolve().parents[1]
DATA=REPO/'results/analysis'


def packet(name):
    with gzip.open(DATA/f'{name}_20261203.json.gz','rt',encoding='utf8') as stream:
        return json.load(stream)


def interval(rows):
    rng=np.random.default_rng(20261203)
    groups={}
    for r in rows:
        groups.setdefault(r['component'],[]).append(r['scores']['tuned/fusion']-r['scores']['zero/fusion'])
    means=np.array([sum(v) for v in groups.values()])
    sizes=np.array([len(v) for v in groups.values()])
    samples=rng.integers(0,len(means),size=(10000,len(means)))
    return np.quantile(means[samples].sum(1)/sizes[samples].sum(1),[.025,.975])


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'svg.fonttype':'none',
                         'svg.hashsalt':'reteco-crossfit-figure-1','axes.spines.top':False,'axes.spines.right':False})
    data=packet('native_crossfit_results')
    dense=packet('native_step_bottlenecks_dense')['summaries']['dense']['multiple']
    cross=packet('native_step_bottlenecks_crossfit')['summaries']
    fig,(a,b)=plt.subplots(1,2,figsize=(10.7,5.4),gridspec_kw={'width_ratios':[1.05,1]})
    fig.subplots_adjust(left=.15,right=.99,top=.88,bottom=.18,wspace=.32)
    labels=[]; ticks=[]
    domains=list(sorted(data['per_domain']))
    for k,d in enumerate(domains):
        subset=[r for r in data['per_query'] if r['domain']==d]
        delta=data['per_domain'][d]['effects']['delta']
        lo,hi=interval(subset)
        y=len(domains)-k
        a.plot([lo,hi],[y,y],color='#7c929a',lw=1.4)
        a.scatter(delta,y,color='#12636e',s=23,zorder=3)
        ticks.append(y);labels.append(f"{d}   ({len(subset)})")
    estimate=data['paired_inference']['estimates']['delta']
    lo,hi=estimate['shared_support_ci95']
    a.plot([lo,hi],[0,0],color='#152d35',lw=2.5)
    a.scatter(estimate['point'],0,s=45,marker='D',color='#152d35',zorder=3)
    a.axvline(0,color='#666666',lw=.8,ls='--')
    a.set_yticks(ticks+[0],labels+['13-domain mean'])
    a.set_ylim(-.7,13.8); a.set_xlabel('Change in nDCG@10');a.grid(axis='x',alpha=.12)
    a.set_title('Reranker tuning on held-out evidence',loc='left',fontweight='bold',fontsize=12,pad=12)
    a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
    states=['already_complete','missing_in_pool','too_few_positives','positive_identity']
    state_labels=['Complete in top 10','Evidence absent from top 100','Too few relevant top-10 slots','Enough slots, wrong evidence']
    colors=['#216e64','#b66135','#d9b16e','#7397b1']
    records=[dense,cross['zero/fusion']['multiple'],cross['tuned/fusion']['multiple']]
    for x,rec in enumerate(records):
        assert sum(rec['counts'].values())==584
        bottom=0
        for s,col in zip(states,colors,strict=True):
            pct=100*rec['domain_macro_state_fraction'][s]
            b.bar(x,pct,width=.63,bottom=bottom,color=col,edgecolor='white',linewidth=.75)
            b.text(x,bottom+pct/2,f'{pct:.1f}',ha='center',va='center',
                   color='white' if s in states[:2] else '#152d35',fontsize=9)
            bottom+=pct
        assert abs(bottom-100)<1e-8
    b.set_xlim(-.6,2.6);b.set_ylim(0,100);b.set_xticks(range(3),['Dense','Zero-shot\nfusion','Tuned\nfusion'])
    b.set_ylabel('Share of queries, domain macro (%)')
    b.set_title('Where multi-document coverage stops',loc='left',fontweight='bold',fontsize=12,pad=12)
    from matplotlib.patches import Patch
    handles=[Patch(facecolor=c,label=s) for c,s in zip(colors,state_labels,strict=True)]
    fig.legend(handles=handles,loc='lower center',ncol=2,bbox_to_anchor=(.74,-.003),frameon=False,
               fontsize=8,columnspacing=1,handlelength=1)
    dest=REPO/'docs/figures/native_held_evidence_20261203.svg'
    fig.savefig(dest,metadata={'Date':None},bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
    print(dest)


if __name__=='__main__':
    main()
