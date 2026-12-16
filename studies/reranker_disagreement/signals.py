import sys,json,numpy as np
sys.path.insert(0,sys.argv[1]+'/scripts')
from selection_calibration import all_primary
from two_stage_selector import baseline_indices,final_order,e5_term
from truncation_mechanism import single_swap_pool
from depth_analysis_common import ndcg10
db=all_primary();rows=[]
for ds in ['fiqa','nfcorpus','scifact']:
 a,b=[db[ds+'::'+k]['queries'] for k in ('bge','qwen')]
 for q,r in a.items():
  assert r['docs']==b[q]['docs'] and r['rel']==b[q]['rel']
  pool=single_swap_pool(r,baseline_indices(r,15),'bm25_top')[0]
  docs=[r['docs'][i] for i in pool]
  assert len(set(docs))==15
  def sel(x):return np.asarray(x,float)[pool].tolist()
  y=[ndcg10(final_order(t,pool)[:10],r['rel']) for t in [r,b[q]]]
  rows.append([ds,sel(r['dense']),e5_term(docs,r['e5rank']).tolist(),sel(r['rerank']),sel(b[q]['rerank']),[int(r['rel'].get(d,0)) for d in docs],sorted(map(int,r['rel'].values()),reverse=True)[:10],y])
 print(ds,len(rows),flush=True)
json.dump(rows,open('signals.json','x'))
