"""Account for every native mixed-system nDCG change using already frozen scores."""
from collections import defaultdict
import argparse
from pathlib import Path
import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS,load,save
from ir_metrics import ndcg_at_k
from native_second_retriever_order import PUBLIC
from score_query_fusion_ce import digest


def main(root):
    work=root/'experiments/second-retriever-order-20261203'
    locked=load(PUBLIC/'native_second_retriever_order_rankings_20261203.json.gz')
    source=load(work/'retrieval.json.gz')
    assert digest(source['rows'])==locked['retrieval_sha256'] and digest(locked['rows'])==locked['sha256']
    by_id={(r['domain'],r['qid']):r for r in source['rows']}
    labels=label_bank(locked['rows'],root/'data/track1_tempo',None,'reteco')
    recorded={(r['domain'],r['qid']):r for r in locked['rows']}
    rows=[]
    for f in range(3):
        base=load(root/f'experiments/native-crossfit-20261203/fold{f}/tuned-scores.json.gz')
        mixed=load(work/f'fold{f}-scores.json.gz')
        assert digest(base['rows'])==base['row_sha256']==mixed['inherited_cache']['row_sha256']
        assert digest(mixed['rows'])==mixed['row_sha256'] and base['model_sha256']==mixed['model_sha256']
        indexed={(s['domain'],s['qid']):s for s in base['rows']}
        for new in mixed['rows']:
            key=new['domain'],new['qid']
            r=by_id[key]; old=indexed[key]; reference=recorded[key]
            assert old['docs']==r['first'] and new['docs']==r['mixed']
            shared=set(r['first'])&set(r['mixed'])
            ce={d:x['score'] for d,x in zip(old['docs'],old['documents'],strict=True)}
            for d,x in zip(new['docs'],new['documents'],strict=True):
                if d in ce:assert ce[d]==x['score']
                ce[d]=x['score']
            rr=defaultdict(float)
            for order in (r['first'],r['second']):
                for rank,d in enumerate(order,1):rr[d]+=1/(60+rank)
            def rank(pool,reference_docs):
                values=np.zeros(len(pool))
                for scores in (ce,rr):
                    raw=np.asarray([scores[d] for d in pool])
                    ref=np.asarray([scores[d] for d in reference_docs])
                    if ref.std()>1e-12:values+=(raw-ref.mean())/ref.std()
                return [pool[i] for i in np.argsort(-values,kind='stable')]
            oldpool,newpool=r['first'],r['mixed']
            gold=labels[key]
            names={a+b:ndcg_at_k(rank(sel,ref),gold) for a,sel in [('o',oldpool),('n',newpool)]
                   for b,ref in [('o',oldpool),('n',newpool)]}
            final=reference['ranks']['rrf'];prior=reference['ranks']['base']
            assert rank(newpool,newpool)==final
            baseline=ndcg_at_k(prior,gold)
            denom=sum(1/np.log2(i+2) for i in range(min(10,len(gold))))
            def worth(rank,scope):
                return sum(1/np.log2(i+2) for i,d in enumerate(rank[:10]) if d in gold and d in scope)/denom
            added=set(newpool)-set(oldpool); dropped=set(oldpool)-set(newpool)
            metrics=dict(total=names['nn']-baseline,new_candidates=worth(final,added),dropped_candidates=-worth(prior,dropped),
                common_rank=worth(final,shared)-worth(prior,shared),old_pool_scoring=names['oo']-baseline,
                pool_effect=.5*(names['no']-names['oo']+names['nn']-names['on']),
                reference_effect=.5*(names['on']-names['oo']+names['nn']-names['no']),
                newly_added_positive=len(gold&added),newly_removed_positive=len(gold&dropped),
                new_positive_in_final_ten=len(set(final[:10])&gold&added),old_positive_in_original_ten=len(set(prior[:10])&gold&dropped),
                **{'rrf_'+k:v for k,v in names.items()})
            assert all(abs(metrics['total']-sum(metrics[k] for k in split))<1e-12 for split in [
                ('new_candidates','dropped_candidates','common_rank'),('old_pool_scoring','pool_effect','reference_effect')])
            rows.append(dict(domain=key[0],qid=key[1],component=reference['component'],metrics=metrics))
    assert len(rows)==len(recorded)==767
    keys=list(rows[0]['metrics'])
    values=np.array([[r['metrics'][k] for k in keys] for r in rows])
    groups=[np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    macro=np.mean([values[g].mean(0) for g in groups],axis=0)
    contrasts=keys[:7]
    inference=paired_intervals(rows,groups,values[:,:7],DOMAINS,contrasts,[r['component'] for r in rows])
    save(PUBLIC/'native_second_retriever_accounting_20261203.json.gz',dict(rows=rows,macro=dict(zip(keys,macro.tolist(),strict=True)),
        paired=inference,rank_sha256=locked['sha256'],scope='Post-result exact decomposition, no new fit or policy promotion'))
    print(dict(zip(keys,macro.tolist(),strict=True)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(cli.parse_args().root)
