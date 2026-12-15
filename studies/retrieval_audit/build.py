"""Build replay rows using the RETECO ranking implementation and complete benchmark qrels."""
import sys, json, gzip
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'scripts'))
from selection_calibration import all_primary
from two_stage_selector import baseline_indices,two_stage_indices,stage1_indices,final_order
from truncation_mechanism import single_swap_pool, direct_two_stage
from depth_analysis_common import ndcg10
db=all_primary()
rows=[]
for ds,n in [('fiqa',648),('nfcorpus',323),('scifact',300)]:
 a,b=[db[ds+'::'+r]['queries'] for r in ['bge','qwen']]
 assert set(a)==set(b) and len(a)==n
 for q,r in a.items():
  assert all(r[k]==b[q][k] for k in ['docs','rel','e5rank','bmrank','dense'])
  base=baseline_indices(r,15)
  pools={'dual':base,'swap':single_swap_pool(r,base,'bm25_top')[0],'dense':single_swap_pool(r,base,'next_mxbai')[0],'stage':two_stage_indices(r),'triple':stage1_indices(r,15),'boundary':direct_two_stage(r,'boundary')[0],'full':list(range(100))}
  ranks={k:[final_order(t,v)[:10] for t in (r,b[q])] for k,v in pools.items()}
  rows.append(dict(ds=ds,q=q,rel=r['rel'],ranks=ranks))
for k in ranks:
 print(k,sum(sum(ndcg10(rank,x['rel']) for x in rows if x['ds']==d for rank in x['ranks'][k])/(2*n) for d,n in [('fiqa',648),('nfcorpus',323),('scifact',300)])/3)
with gzip.open('rows.json.gz','xt') as f:json.dump(rows,f)

