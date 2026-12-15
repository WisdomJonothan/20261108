import sys, gzip,json,itertools
from pathlib import Path
import numpy as np
p=Path('../matched')
sys.path[:0]=[str(p),str(Path(__file__).resolve().parents[3]/'scripts')]
from m2_protocol_controls import all_primary,rank_dict,ndcg10,load_json,by_qid,report_paths
primary=all_primary()
old=load_json(p/'corrected.json.gz')['datasets']
out={}
for ds,block in old.items():
 score=by_qid(load_json(p/f'm2_scores_{ds}.json.gz'))
 refs={k:by_qid(load_json(v)) for k,v in report_paths(ds).items() if k in ('e5','bm25')}
 out[ds]={}
 for q in block['qids']:
  r=primary[ds+'::bge']['queries'][q]; t=score[q];docs=r['docs']
  assert docs==t['mxbai_pool_docs'] and len(set(docs))==100
  mx=np.array(r['dense']); ce=np.array([primary[ds+'::'+rr]['queries'][q]['rerank'] for rr in ('bge','qwen')])
  def ranks(key):
   full={str(d):i+1 for i,d in enumerate(refs[key][q]['docs'][:100])}
   local=rank_dict(docs,t['mxbai_pool_'+key+'_scores'])
   a=np.array([full.get(d,np.inf) for d in docs]); b=np.array([local[d] for d in docs])
   return [a,b,np.where(np.isfinite(a),b,np.inf),np.where(np.isfinite(a),a,b)]
  E=ranks('e5'); B=ranks('bm25')
  def z(x):return (x-x.mean(-1,keepdims=True))/np.where(x.std(-1,keepdims=True)==0,1,x.std(-1,keepdims=True))
  rec={}
  for e,b in [(0,0),(1,0),(0,1),(1,1),(0,2),(0,3),(2,0),(3,0)]:
   dual=1/(61+np.arange(100))+1/(60+E[e])
   three=dual+1/(60+B[b])
   top=lambda x:np.argsort(-x,kind='stable')
   base=top(dual)[:15]; first=top(three)[:25]
   ts=first[top(z(mx[first])+20/(19+E[e][first])+20/(19+B[b][first]))[:15]]
   drop=min(base,key=lambda i:(dual[i],i))
   add=min(set(range(100))-set(base),key=lambda i:(B[b][i],i))
   swap=[i for i in base if i!=drop]+[add]
   sets=np.array([base,first[:15],ts,swap])
   fused=z(mx[sets])+z(ce[:,sets])+20/(19+E[e][sets])
   order=np.take_along_axis(sets[None,:,:],top(fused),axis=-1)
   vals=[[ndcg10([docs[j] for j in idx[:10]],r['rel']) for idx in row] for row in order]
   if (e,b) in [(0,0),(1,1)]:
    for i,rr in enumerate(['bge','qwen']):
     ref=block['protocols']['AB'[e]][rr][q]
     for j,k in enumerate(['two_way_rrf_k15','three_way_rrf_k15','two_stage_k15']):
      assert abs(vals[i][j]-ref[k])<1e-10,(ds,q,k,vals[i][j],ref[k])
   rec[str(e)+str(b)]=vals
  out[ds][q]=rec
 print(ds,len(out[ds]),flush=True)
with gzip.open('scores.json.gz','xt') as f:json.dump(out,f)

