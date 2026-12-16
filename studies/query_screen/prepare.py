import sys,json,numpy as np
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root/'github_repo/scripts'))
from selection_calibration import all_primary
from two_stage_selector import baseline_indices,final_order
from truncation_mechanism import single_swap_pool
from depth_analysis_common import ndcg10
db=all_primary();Z=np.load('expanded.npz');texts=[];groups=[];ids=[]
for ds in ['fiqa','nfcorpus','scifact']:
 p=root/('data/fiqa' if ds=='fiqa' else 'experiments/_official_'+ds+'_work/'+ds)
 lookup={str(x['_id']):x['text'] for x in map(json.loads,open(p/'queries.jsonl',encoding='utf8'))}
 a,b=[db[ds+'::'+k]['queries'] for k in ('bge','qwen')]
 for q,r in a.items():
  j=len(texts);assert Z['D'][j]==ds
  pool=single_swap_pool(r,baseline_indices(r,15),'bm25_top')[0]
  assert np.allclose(Z['Y'][j,0],[ndcg10(final_order(t,pool)[:10],r['rel']) for t in [r,b[q]]],rtol=0,atol=1e-10)
  texts.append('query: '+lookup[str(q)]);ids.append(ds+'_'+str(q));groups.append([ds+'_'+str(k) for k,v in r['rel'].items() if v>0])
 print(ds,len(texts),flush=True)
assert len(set(ids))==1271
json.dump([texts,groups,ids],open('private_queries.json','x'))
