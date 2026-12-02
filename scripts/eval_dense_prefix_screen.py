"""Compute an explicitly label-informed upper screen, never competition rankings."""
from collections import defaultdict
from pathlib import Path
import numpy as np

from conditional_residual_retrieval import load,save,file_sha
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap


def main():
    root=Path('D:/RETECO')
    work=root/'experiments/dense-prefix-screen-20261202'
    p=load(work/'prepared.private.json.gz')
    profile=load(work/'window-profile.json.gz')
    assert digest([p['rows'],p['documents']])==p['sha256']==profile['prepared_sha256']
    assert digest(profile['rows'])==profile['sha256']
    assert file_sha(work/'window-vectors.npy')==profile['vector_sha256']
    assert file_sha(work/'query-vectors.npy')==p['query_vectors_sha256']
    q=np.load(work/'query-vectors.npy')
    windows=np.load(work/'window-vectors.npy')
    spans=defaultdict(list)
    for i,r in enumerate(profile['rows']):
        spans[r['domain'],r['docid']].append((r['start'],i))
    groups=defaultdict(lambda:defaultdict(list))
    output=[]
    for r in p['rows']:
        query=q[r['query_vector_index']]
        docs=r['docs']
        where={d:i for i,d in enumerate(docs)}
        old=np.array(r['original_scores'])
        first,tail=old.copy(),old.copy()
        positive=set(r['positives'])
        cosine={}
        for d in positive:
            ordered=sorted(spans[r['domain'],d])
            assert ordered[0][0]==0
            values=windows[[i for _,i in ordered]]@query
            i=where[d]
            first[i]=max(old[i],float(values[0]))
            if len(values)>1:
                tail[i]=max(old[i],float(values[1:].max()))
            cosine[d]=dict(archived_head=float(old[i]),fresh_head=float(values[0]),
                           tail_max=float(values[1:].max()) if len(values)>1 else None)
        orders=np.array(r['file_orders'])
        def rank(values):
            return [docs[i] for i in np.lexsort((orders,-values))[:100]]
        ranks=dict(original=r['original'],old_replay=rank(old),fresh_head_only=rank(first),tail=rank(tail))
        scores={}
        ideal=sum(1/np.log2(i+2) for i in range(min(10,len(positive))))
        for name,seq in ranks.items():
            c=len(set(seq)&positive)
            scores[name+'/recall100']=c/len(positive)
            scores[name+'/oracle_ndcg10']=sum(1/np.log2(i+2) for i in range(min(10,c)))/ideal
        for metric in ('recall100','oracle_ndcg10'):
            scores['tail_minus_old/'+metric]=scores['tail/'+metric]-scores['original/'+metric]
            scores['tail_minus_fresh_head/'+metric]=scores['tail/'+metric]-scores['fresh_head_only/'+metric]
        for key,value in scores.items():
            groups[r['cohort']][key].append((r['domain'],r['qid'],value))
        output.append(dict(domain=r['domain'],qid=r['qid'],cohort=r['cohort'],scores=scores,
                           positive_window_cosines=cosine,ranks=ranks,
                           archived_replay_same=set(ranks['old_replay'])==set(r['original'])))
    panels={c:{k:bootstrap(v) for k,v in group.items()} for c,group in groups.items()}
    primary=all(panels[c]['tail_minus_old/recall100']['point']>=.05 for c in ('242','191'))
    numerical_guard=all(panels[c]['tail_minus_fresh_head/recall100']['point']>=.04 for c in ('242','191'))
    result=dict(panels=panels,rows=output,sha256=digest(output),primary_gate=primary,
                fresh_head_guard=numerical_guard,advance_to_full_index=primary and numerical_guard,
                prepared_sha256=p['sha256'],inference_cost=profile,
                scope='Label-informed optimistic TRAIN upper screen, positive tails only. This is not an actual retrieval/system score and never a competition prediction.')
    save(root/'github_repo/results/analysis/dense_prefix_screen_20261202.json.gz',result)
    print('Optimistic tail gate',primary,'numerical guard',numerical_guard,'advance',result['advance_to_full_index'])
    for c,m in panels.items():
        print(c,{k:round(v['point'],6) for k,v in m.items()})


if __name__=='__main__':
    main()
