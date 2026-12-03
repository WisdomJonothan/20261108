"""Plot the rank-21 boundary and observed treatment of new native positives."""
from pathlib import Path
import json
import gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path(__file__).resolve().parents[1]
    with gzip.open(root/'results/analysis/native_single_source_floor_20261203.json.gz','rt',encoding='utf8') as stream:
        data=json.load(stream)
    counts=data['counts']
    k,c=data['cutoff'],data['rrf_constant']
    boundary=(k-c)/2
    assert boundary==data['exclusive_strictly_below_all_dual_when_rank_over']==20
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'reteco-overlap-floor',
                         'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    fig,(a,b)=plt.subplots(1,2,figsize=(9.6,3.5),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(left=.09,right=.98,top=.87,bottom=.22,wspace=.34)
    ranks=np.arange(1,k+1)
    a.axvspan(boundary+.5,k,alpha=.12,color='#bd7b47',lw=0)
    a.plot(ranks,1/(c+ranks),lw=2.3,color='#1e6770',label='Listed by one retriever')
    a.axhline(2/(c+k),ls='--',lw=1.8,color='#984629',label='Minimum if both list it')
    a.scatter([boundary],[2/(c+k)],color='#232b33',s=22,zorder=3)
    a.set(xlim=(1,100),ylim=(.0055,.0172),xlabel='Rank in the nominating list',ylabel='RRF score before reranking')
    a.set_xticks([1,20,40,60,80,100]);a.set_yticks([.006,.009,.0125,.016],['.006','.009','.0125','.016'])
    a.set_title('When a single vote falls below every double vote',fontsize=10.7,fontweight='bold',loc='left')
    a.legend(loc='upper right',frameon=False,fontsize=8)
    idx=np.arange(2)
    for i,(key,title,color) in enumerate([('ce_top10','BGE alone','#24757a'),('fused_top10','BGE + shallow RRF','#b5643e')]):
        heights=[counts[f'{group}_{key}'] for group in ('rank_1_to_20','rank_21_to_100')]
        bars=b.bar(idx+(i-.5)*.34,heights,width=.32,color=color,label=title)
        b.bar_label(bars,padding=2,fontsize=10)
    b.set_xticks(idx,[f"Ranks 1–20\n({counts['rank_1_to_20']} positives)",f"Ranks 21–100\n({counts['rank_21_to_100']} positives)"])
    b.set(ylim=(0,26),ylabel='New positives reaching top 10')
    b.set_title('What happened to 187 new positives',fontsize=10.7,fontweight='bold',loc='left')
    b.set_yticks([0,5,10,15,20,25]);b.legend(loc='upper right',frameon=False,fontsize=8)
    dest=root/'docs/figures/single_source_floor_20261203.svg'
    fig.savefig(dest,bbox_inches='tight',pad_inches=.12,metadata={'Date':None})
    plt.close(fig)
    print(dest)


if __name__=='__main__':
    main()
