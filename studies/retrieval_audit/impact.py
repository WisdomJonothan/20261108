"""Offline paired vs separate certification with identical masks, queries and assessment order.
Count the first moment the sign cannot change for ANY completion of the remaining masked entries.
"""
import sys, numpy as np, itertools, json, math, collections
from fixture import prepare
from audit import D,ideal
from functools import lru_cache

def bound(num,n,m,coeff):
 # minimize (num + sum(c_i * grade_i)) / IDCG(updated grades).
 # Extra grades after 10 positives can only help by negative coefficients.
 if m>=10:return (num+2*sum(min(x,0.) for x in coeff))/ideal(n,m)
 a=sorted(coeff)
 s=[0.]
 for c in a:s.append(s[-1]+c)
 return min((num+s[i]+s[j])/ideal(n+i-j,m+j) for i in range(len(a)+1) for j in range(i+1))
def limits(N,n,m,U):
 l,r=N
 x=[a for a,b in U.values()];y=[b for a,b in U.values()]
 c=[a-b for a,b in U.values()]
 low=l-r+2*sum(min(v,0) for v in c)
 high=l-r+2*sum(max(v,0) for v in c)
 small=ideal(n,m);big=ideal(n,m+len(c))
 return (bound(l-r,n,m,c),-bound(r-l,n,m,[-v for v in c]),bound(l,n,m,x)+bound(-r,n,m,[-v for v in y]),-bound(-l,n,m,[-v for v in x])-bound(r,n,m,y),low/(small if low<0 else big),high/(big if high<0 else small))
def prep(data,a,b):
 ret=[]
 for q,rel,ranks in data:
  w=collections.defaultdict(lambda:[0.,0.])
  for i,key in enumerate([a,b]):
   for rr in ranks[key]:
    for d,v in zip(rr,D):w[d][i]+=v/2
  h=collections.Counter(rel.values())
  N=[sum(v[i]*rel.get(d,0) for d,v in w.items()) for i in [0,1]]
  ret.append((N,h[1],h[2],[(d,v,rel[d]) for d,v in sorted(w.items()) if d in rel]))
 return ret
def trial(info,rate,rng):
 state=[];todos=[]
 for q,(N,n,m,docs) in enumerate(info):
  v=N.copy();u={}
  for d,c,g in docs:
   if rng.random()<rate and (not g or n+m>1):
    u[d]=c
    for j in [0,1]:v[j]-=g*c[j]
    n-=int(g==1);m-=int(g==2)
    todos.append((q,d,c,g))
  state.append((v,n,m,u))
 sizes=len(todos)
 times={}
 for mode in ['gap','norm','impact','random']:
  order=todos.copy()
  if mode=='random':rng.shuffle(order)
  elif mode=='norm':order.sort(key=lambda t:(-abs(t[2][0]-t[2][1])/ideal(*state[t[0]][1:3]),-max(t[2])))
  elif mode=='impact':
   # Conditional mean interval width after fixing a label, uniform grade prior.
   def priority(t):
    q,d,c,_=t;v,n,m,u=state[q]
    delta=v[0]-v[1]
    def width(val,j,k,ws):return -bound(-val,j,k,[-w for w in ws])-bound(val,j,k,ws)
    ws=[l-r for doc,(l,r) in u.items() if doc!=d]
    diff=c[0]-c[1]
    shrink=width(delta,n,m,ws+[diff])-sum(width(delta+g*diff,n+(g==1),m+(g==2),ws) for g in range(3))/3
    return (-round(shrink,12),-max(c))
   order.sort(key=priority)
  else:order.sort(key=lambda t: (-abs(t[2][0]-t[2][1]) if mode=='gap' else -max(t[2]),-max(t[2])))
  S=[[N.copy(),n,m,u.copy()] for N,n,m,u in state]
  B=np.array([limits(*s) for s in S])
  total=B.sum(0)
  for i in range(sizes+1):
   assert total[0]+1e-8>=total[2] and total[1]-1e-8<=total[3]
   assert total[0]+1e-8>=total[4] and total[1]-1e-8<=total[5]
   for k,label in [(0,'paired'),(2,'separate'),(4,'simple')]:
    if total[k]>1e-10 or total[k+1]<-1e-10:
     assert (total[k]>0)==(truth>0)
     times.setdefault(mode+'_'+label,i)
   if i==sizes or (mode+'_separate' in times and mode+'_simple' in times):break
   q,d,c,g=order[i];v,n,m,u=S[q]
   del u[d];v[0]+=c[0]*g;v[1]+=c[1]*g
   S[q][1]+=int(g==1);S[q][2]+=int(g==2)
   total-=B[q];B[q]=limits(*S[q]);total+=B[q]
 assert len(times)==12
 return dict(hidden=sizes,**times)
if __name__=='__main__':
 rng=np.random.default_rng(221215)
 results=[]
 for ds,name in [('trec','trec-covid'),('touche','webis-touche2020')]:
  data=prepare(ds,name)
  for a,b in itertools.combinations(data[0][2],2):
   info=prep(data,a,b)
   truth=np.mean([(v[0]-v[1])/ideal(n,m) for v,n,m,_ in info])
   if abs(truth)<1e-10:continue
   for rep in range(8):
    res=trial(info,.5,rng)
    results.append(dict(ds=ds,a=a,b=b,truth=truth,rep=rep,**res))
  rows=[r for r in results if r['ds']==ds]
  print(ds,len(rows),{k:round(np.mean([r[k] for r in rows]),2) for k in res},flush=True)
  json.dump(results,open('impact_replay.json','w'),indent=1)

