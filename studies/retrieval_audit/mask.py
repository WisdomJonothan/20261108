"""Out-of-sample sensitivity sanity check using hidden existing judgments only.
Does not assume the original qrels are complete. Inputs are restricted candidate reports.
"""
import sys,gzip,json,zipfile,collections,glob,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1])/'scripts'))
from two_stage_selector import final_order,baseline_indices,stage1_indices,two_stage_indices
from truncation_mechanism import single_swap_pool
from audit import D,ideal,curve
from sklearn.metrics import roc_auc_score
def prepare(ds,name):
 root=Path(sys.argv[2])
 z=zipfile.ZipFile(root/'datasets'/(name+'.zip'))
 qs=collections.defaultdict(dict)
 for line in z.read(next(j for j in z.namelist() if j.endswith('test.tsv'))).decode().splitlines()[1:]:
  q,d,v=line.split();v=int(v)
  if v>=0:qs[q][d]=v
 def load(p):return json.load(gzip.open(next((root/(ds+'_probe')).glob('*_'+p+'_report.json.gz'))))['rows']
 rr=load('mxbai');qw={str(x['qid']):x for x in load('qwen')};E={str(x['qid']):x for x in load('e5')}
 top=[]; assert len(rr)==len(qw)==len(E)==len(qs)
 for x in rr:
  q=str(x['qid']);docs=x['mxbai_docs'];assert docs==qw[q]['docs']
  r=dict(docs=docs,dense=x['mxbai_dense'],e5rank={d:i+1 for i,d in enumerate(E[q]['docs'])},bmrank={d:i+1 for i,d in enumerate(x['bm25_docs'])})
  base=baseline_indices(r,15)
  pools={'first10':list(range(10)),'first15':list(range(15)),'dual':base,'swap':single_swap_pool(r,base,'bm25_top')[0],'triple':stage1_indices(r,15),'stage':two_stage_indices(r),'three25':stage1_indices(r,25),'all':list(range(100))}
  ranks={k:[final_order(dict(r,rerank=ce),v)[:10] for ce in [x['mxbai_bge'],qw[q]['bge']]] for k,v in pools.items()}
  top.append((q,qs[q],ranks))
 return top
def one(data,a,b):
 items=[]
 for q,rel,ranks in data:
  w=collections.Counter()
  for sign,method in [(1,a),(-1,b)]:
   for rr in ranks[method]:
    for d,v in zip(rr,D):w[d]+=v*sign/2
  h=collections.Counter(rel.values())
  num=sum(v*rel.get(d,0) for d,v in w.items())
  items.append((num,h[1],h[2],[(d,v,rel[d]) for d,v in sorted(w.items()) if d in rel]))
 return items
def run(data,rng,rate):
 res=[]
 for a,b in itertools.combinations(data[0][2],2):
  info=one(data,a,b)
  truth=np.mean([v/ideal(n,m) for v,n,m,_ in info])
  if abs(truth)<1e-10:continue
  for trial in range(30):
   reduced=[];base=0.;hidden=0
   for val,n,m,docs in info:
    u=[]
    for d,c,g in docs:
     if rng.random()<rate and (g==0 or n+m>1):
      u.append((c,d));val-=g*c;n-=int(g==1);m-=int(g==2);hidden+=1
    base+=val/ideal(n,m)
    reduced.append((val,n,m,u))
   if abs(base)<1e-11:continue
   sign=1 if base>0 else -1
   dp=np.full(hidden+1,np.inf);dp[0]=0.;greedy=[]
   for val,n,m,u in reduced:
    if not u:continue
    cv=curve((val*sign,n,m,sorted((c*sign,d) for c,d in u)),True,len(u))
    nxt=dp.copy()
    for i,(v,h) in enumerate(cv[1:],1):
     if v<0:nxt[i:]=np.minimum(nxt[i:],dp[:-i]+v)
    dp=nxt
    greedy.extend([-abs(c)*2/ideal(n,m) for c,d in u])
   flip=np.flatnonzero(abs(base)+dp < -1e-10)
   k=int(flip[0]) if len(flip) else hidden+1
   assert (truth*base>0 or k<=hidden)
   g=np.searchsorted(np.cumsum(sorted([-v for v in greedy],reverse=True)),abs(base))+1
   res.append([a,b,trial,truth,base/len(data),hidden,k,int(g),int(truth*base<0)])
 return res
if __name__=='__main__':
 rng=np.random.default_rng(1122);out={}
 for ds,name in [('trec','trec-covid'),('touche','webis-touche2020')]:
  data=prepare(ds,name)
  for rate in [.2,.5,.8]:
   res=run(data,rng,rate);out[f'{ds}_{rate}']=res
   y=[x[-1] for x in res]
   print(ds,rate,len(y),sum(y),'AUC margin,exact K,absolute discount bound',*[round(roc_auc_score(y,[-abs(x[i]) for x in res]),4) for i in [4,6,7]],flush=True)
 json.dump(out,open('mask.json','w'))

