"""Independent exhaustive checks of per-query bounds and small simultaneous certificates."""
from itertools import product, combinations
import json, numpy as np
from hindsight import oracle
from replication import bounds
from audit import curve,ideal
from impact import bound
rng=np.random.default_rng(815)
for test in range(150):
 n=int(rng.integers(1,13));m=int(rng.integers(0,13));k=1+test%5
 x=float(rng.normal());c=sorted(rng.normal(size=k))
 for max_grade in (1,2):
  vals=curve((x,n,m,[(v,i) for i,v in enumerate(c)]),max_grade==2,k)
  smallest=np.full(k+1,np.inf)
  for grades in product(range(max_grade+1),repeat=k):
   cost=k-grades.count(0)
   v=(x+np.dot(grades,c))/ideal(n+grades.count(1),m+grades.count(2))
   smallest[cost]=min(smallest[cost],v)
  assert np.allclose(smallest,[v+x/ideal(n,m) for v,_ in vals],atol=1e-12,rtol=0)
 assert abs(bound(x,n,m,c)-min(smallest))<1e-12
print("150 graded and binary per-query checks passed")
L,R=np.array(list(combinations(range(3),2))).T
for j in range(24):
 base=np.array([.4,.31,.35]);m=12 if j%2 else 3
 weights=rng.uniform(0,.4,size=(5,3));grades=rng.integers(0,3,size=5)
 truth=(base+grades@weights)/ideal(2+int(sum(grades==1)),m+int(sum(grades==2)))
 U=[(0,w,g) for w,g in zip(weights,grades)]
 S=[(base[L]-base[R],2,m,{i:v[L]-v[R] for i,v in enumerate(weights)})]
 result=oracle((S,U,truth,L,R,['a','b','c']))
 def succeeds(reveal):
  opts=[(g,) if i in reveal else range(3) for i,g in enumerate(grades)]
  for gs in product(*opts):
   scores=base+gs@weights
   if scores.argmax()!=truth.argmax():return False
  return True
 best=next(k for k in range(6) if any(succeeds(t) for t in combinations(range(5),k)))
 assert best==result['known_labels_cost']==result['lower_bound']
print("24 exhaustive small multicandidate checks passed")

