"""At existing qrels, vary only previously unlisted entries in the union of top tens."""
import collections, json, itertools
from pathlib import Path
import numpy as np
from replication import bounds,prepare,ideal,D

def current(data):
 keys=list(data[0][2])
 A=len(keys);L,R=np.array(list(itertools.combinations(range(A),2))).T
 def edges(v):return v[L]-v[R]
 total=np.zeros((2,len(L)));document_count=missing=0;truth=np.zeros(A)
 for q,rel,ranks in data:
  W=collections.defaultdict(lambda:np.zeros(A))
  for i,k in enumerate(keys):
   for rank in ranks[k]:
    for d,v in zip(rank,D):W[d][i]+=v/2
  N=sum((rel.get(d,0)*v for d,v in W.items()),np.zeros(A))
  h=collections.Counter(rel.values());n,m=h[1],h[2]
  assert n+m>0 and not (set(h)-{0,1,2})
  truth+=N/ideal(n,m)
  u={d:edges(v) for d,v in W.items() if d not in rel}
  total+=bounds(edges(N),n,m,u)
  missing+=len(u);document_count+=len(W)
 truth/=len(data);lo,hi=total/len(data)
 assert (lo<=truth[L]-truth[R]+1e-9).all() and (hi>=truth[L]-truth[R]-1e-9).all()
 worst=np.zeros((A,A));worst[L,R]=lo;worst[R,L]=-hi
 regret=-worst.min(1)
 p=truth.argmax();j=worst[p].argmin()
 r=regret.argmin()
 return dict(queries=len(data),union=document_count,missing=missing,
             scores=dict(zip(keys,truth)),leader=keys[p],challenger=keys[j],
             leader_vs_challenger=[worst[p,j],-worst[j,p]],
             minimax=keys[r],max_regret=dict(zip(keys,regret)),decided_pairs=int(sum((lo>1e-10)|(hi< -1e-10))),
             ranges={keys[a]+' minus '+keys[b]:[x,y] for a,b,x,y in zip(L,R,lo,hi)})
if __name__=='__main__':
 report={ds:current(prepare(ds)) for ds in ('trec','touche')}
 for ds,r in report.items(): print(ds,{k:v for k,v in r.items() if k not in ('ranges','scores','max_regret')},float(r['max_regret'][r['minimax']]))
 Path('unlisted_replay.json').write_text(json.dumps(report,indent=1))

