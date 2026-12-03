"""Draw the upstream and delivered evidence changes on the same native questions."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from conditional_residual_retrieval import load
from evaluate_fixed_pool_cutoff import PUBLIC


def main():
    x=load(PUBLIC/'native_second_source_step_flow_20261203.json.gz')['reports']['all_annotated']['shallow']
    assert x['queries']==714 and x['n_steps']==1759
    totals=x['totals'];m=x['macro']
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'native-step-flow-20261203','font.size':10})
    fig,(left,right)=plt.subplots(1,2,figsize=(9.2,3.15),gridspec_kw={'width_ratios':[1,1.03]})
    colors=('#5d7188','#14776f')
    for ax in (left,right):
        ax.spines[['right','top']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dee3e7',lw=.65)
    categories=['Candidate pool (100)','Returned results (10)']
    ypos=np.array([1.,0.])
    for j,(arm,lab) in enumerate([('old','Original system'),('new','Two-source system')]):
        vals=[100*m[arm+'_'+k] for k in ('pool','head')]
        bars=left.barh(ypos+.13-.26*j,vals,height=.23,color=colors[j],label=lab)
        left.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    left.set(yticks=ypos,yticklabels=categories,xlim=(0,100),xlabel='Covered steps, 13-domain macro (%)')
    left.set_title('Availability and delivery',loc='left',fontweight='bold')
    left.legend(loc='upper left',bbox_to_anchor=(0,-.26),ncol=2,frameon=False,fontsize=8)
    avail=[totals['pool_admissions'],totals['pool_removals']]
    delivered=[totals['head_gains_new_pool'],totals['head_losses_lost_pool']]
    right.barh(ypos,avail,height=.45,color='#cdd7df',label='In candidate pool')
    right.barh(ypos,delivered,height=.45,color=colors[1],label='In corresponding top ten')
    for y,a,b in zip(ypos,avail,delivered,strict=True):
        right.text(a+1,y,str(a),va='center',fontsize=10)
        right.text(b+1,y,str(b),va='center',fontsize=10,color='#11443e',fontweight='bold')
    right.set(yticks=ypos,yticklabels=['Newly available','No longer available'],xlim=(0,82),xlabel='Number of question–step pairs')
    right.set_title('Steps affected by changing the pool',loc='left',fontweight='bold')
    right.legend(loc='upper left',bbox_to_anchor=(0,-.26),ncol=1,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.16,right=.985,top=.86,bottom=.35,wspace=.62)
    target=Path(__file__).resolve().parents[1]/'docs/figures/native_candidate_step_flow_20261203.svg'
    fig.savefig(target,format='svg',metadata={'Date':None},bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
