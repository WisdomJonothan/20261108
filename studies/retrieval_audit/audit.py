"""Missing positives sensitivity. No judgments are changed on disk."""
import numpy as np, gzip,json,math,itertools,collections
from functools import lru_cache
D=[1/math.log2(i+2) for i in range(10)]
@lru_cache(None)
def ideal(n1,n2):
 return sum(D[:min(n1+n2,10)])+sum(D[:min(n2,10)])
def rowinfo(x,a,b,models=(0,1)):
 c=collections.Counter()
 for side,sgn in [(a,1),(b,-1)]:
  for r in models:
   for d,w in zip(x['ranks'][side][r],D):c[d]+=sgn*w/len(models)
 g=x['rel']
 assert set(g.values())<={1,2}
 cnt=collections.Counter(g.values())
 return (sum(v*g.get(d,0) for d,v in c.items()),cnt[1],cnt[2],sorted((v,d) for d,v in c.items() if d not in g))
def curve(ri,graded,limit):
 dc,n1,n2,U=ri
 pref=[0.]
 for v,d in U:pref.append(pref[-1]+v)
 base=dc/ideal(n1,n2)
 ret=[(0.,0)]
 for m in range(1,min(limit,len(U))+1):
  ret.append(min(((dc+pref[m]+pref[h])/ideal(n1+m-h,n2+h)-base,h) for h in range((m if graded else 0)+1)))
 return ret
def score(x,a,b,edits):
 rel=dict(x['rel']);assert set(edits).isdisjoint(rel);rel.update(edits)
 den=sum(v*d for v,d in zip(sorted(rel.values(),reverse=True),D))
 def one(key):
  return sum(sum(w*rel.get(d,0) for d,w in zip(order,D)) for order in x['ranks'][key])/(2*den)
 return one(a)-one(b)
def solve(X,a,b,graded=False,limit=80,only=None,cap=99):
 counts=collections.Counter(x['ds'] for x in X)
 weight=lambda x:1/(len(counts)*counts[x['ds']])
 base=0.;dp=np.full(limit+1,np.inf);dp[0]=0
 back=[];meta=[];missing=neg=0
 for x in X:
  ds=x['ds'];w=weight(x)
  ri=rowinfo(x,a,b)
  dc,n1,n2,u=ri
  base+=dc/ideal(n1,n2)*w
  if only and ds!=only:continue
  missing+=len(u);neg+=sum(c< -1e-12 for c,_ in u)
  cv=curve(ri,graded and ds=='nfcorpus',min(limit,cap))
  if min(v for v,h in cv)>=-1e-15:continue
  new=dp.copy();choice=np.zeros_like(dp,dtype=int)
  for m,(dv,h) in enumerate(cv[1:],1):
   if dv>=0:continue
   z=dp[:-m]+dv*w
   take=z<new[m:]
   choice[m:][take]=m
   new[m:][take]=z[take]
  dp=new;back.append(choice);meta.append((x,cv,u))
 assert base>0
 lower=base+np.minimum.accumulate(dp)
 flips=np.where(lower< -1e-12)[0]
 k=int(flips[0]) if len(flips) else None
 edits={}
 if k is not None:
  j=k
  for choices,(x,cv,u) in zip(back[::-1],meta[::-1]):
   m=int(choices[j]);j-=m
   if m:edits[x['ds'],x['q']]={d:1+int(i<cv[m][1]) for i,(_,d) in enumerate(u[:m])}
  assert j==0 and sum(map(len,edits.values()))==k
  actual=sum(weight(x)*score(x,a,b,edits.get((x['ds'],x['q']),{})) for x in X)
  assert abs(actual-lower[k])<1e-12 and actual<0 and lower[k-1]>=-1e-12
 return dict(delta=base,k=k,unknown=missing,negative=neg,by_domain=dict(collections.Counter(d for d,q in edits)),q=len(edits),before=lower[k-1] if k else None,after=lower[k] if k else None,lower=lower.tolist(),hypothetical=[[d,q,v] for (d,q),v in edits.items()])
if __name__=='__main__':
 X=json.load(gzip.open('rows.json.gz'))
 runs={}
 for a,b in [('swap','dual'),('swap','dense'),('swap','stage'),('stage','dual'),('boundary','triple'),('swap','full'),('dual','triple')]:
  for gr in [False,True]:
   r=solve(X,a,b,gr)
   runs[f'{a}-{b}-{gr}']=r
   print(a,b,gr,r['k'],r['q'],r['by_domain'],r['unknown'],r['negative'],r['before'],r['after'])
 for ds in ['scifact','nfcorpus','fiqa']:
  r=solve(X,'swap','dual',False,only=ds,limit=180)
  print('only',ds,r['k'],r['lower'][-1]);runs[ds]=r
 json.dump(runs,open('audit.json','w'),indent=2)

