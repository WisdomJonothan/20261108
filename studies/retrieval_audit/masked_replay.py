"""Out-of-sample sensitivity sanity check using hidden existing judgments only.
Does not assume the original qrels are complete. Inputs are restricted candidate reports.
"""
import sys,gzip,json,zipfile,collections,glob,itertools
from pathlib import Path
import numpy as np
from fixture import prepare
from sklearn.metrics import roc_auc_score
from audit import D,ideal,curve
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
 json.dump(out,open('mask_replay.json','w'))

