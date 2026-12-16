import sys,json,numpy as np,gzip
from pathlib import Path
sys.path.insert(0,sys.argv[1]+'/scripts')
from two_stage_selector import baseline_indices,final_order,e5_term
from truncation_mechanism import single_swap_pool
from depth_analysis_common import ndcg10
root=Path(sys.argv[2]);rows=[]
for ds in ['quora','nq','dbpedia','climate']:
 def load(k):return json.load(gzip.open(next((root/(ds+'_probe')).glob('*_'+k+'_report.json.gz'))))['rows']
 qw={str(x['qid']):x for x in load('qwen')}
 E={str(x['qid']):x['docs'] for x in load('e5')}
 ref={str(x['qid']):x for x in json.load(open(next(root.glob(ds+'*selection*.json'))))['per_query']['bge']}
 for x in load('mxbai'):
  q=str(x['qid']);dd=x['mxbai_docs']
  assert dd==qw[q]['docs'] and set(dd)==set(x['bm25_docs'])
  r=dict(docs=dd,rel=x['rel'],dense=x['mxbai_dense'],e5rank={d:i+1 for i,d in enumerate(E[q])},bmrank={d:i+1 for i,d in enumerate(x['bm25_docs'])},rerank=x['mxbai_bge'])
  b={q:dict(r,rerank=qw[q]['bge'])}
  assert abs(ndcg10(final_order(r,baseline_indices(r,15))[:10],r['rel'])-ref[q]['two_way_rrf_k15'])<1e-9
  pool=single_swap_pool(r,baseline_indices(r,15),'bm25_top')[0]
  docs=[r['docs'][i] for i in pool]
  assert len(set(docs))==15
  def sel(x):return np.asarray(x,float)[pool].tolist()
  y=[ndcg10(final_order(t,pool)[:10],r['rel']) for t in [r,b[q]]]
  rows.append([ds,sel(r['dense']),e5_term(docs,r['e5rank']).tolist(),sel(r['rerank']),sel(b[q]['rerank']),[int(r['rel'].get(d,0)) for d in docs],sorted(map(int,r['rel'].values()),reverse=True)[:10],y])
 print(ds,len(rows),flush=True)
json.dump(rows,open('restricted.json','x'))
