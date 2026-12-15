"""Finite hidden-label pilot for best-of-eight selection. No use of hidden grades to schedule reviews."""
import sys,numpy as np,itertools,json,collections
from fixture import prepare
from audit import D,ideal
from impact import bound
def setup(data,rate,rng,anchor=None):
 keys=list(data[0][2]); A=len(keys)
 pairs=list(itertools.combinations(range(A),2))
 L,R=np.array(pairs).T
 def edges(V):return V[L]-V[R]
 S=[];U=[];truth=np.zeros(A)
 for q,rel,ranks in data:
  W=collections.defaultdict(lambda:np.zeros(A))
  for i,k in enumerate(keys):
   for rank in ranks[k]:
    for d,v in zip(rank,D):W[d][i]+=v/2
  N=sum((rel.get(d,0)*v for d,v in W.items()),np.zeros(A))
  h=collections.Counter(rel.values());n,m=h[1],h[2]
  truth+=N/ideal(n,m)
  un={}
  for d,v in sorted(W.items()):
   if d not in rel:continue
   g=rel[d]
   if ((rng.random()<rate) if anchor is None else v[anchor]==0) and (not g or n+m>1):
    N-=v*g;n-=int(g==1);m-=int(g==2)
    un[len(U)]=edges(v)
    U.append((len(S),v,g))
  S.append((edges(N),n,m,un))
 return S,U,truth,L,R,keys
def bounds(v,n,m,u):
 if not u:
  val=v/ideal(n,m)
  return np.array([val,val])
 c=np.stack(list(u.values()))
 if m>=10:
  return np.array([v+2*np.minimum(c,0).sum(0),v+2*np.maximum(c,0).sum(0)])/ideal(n,m)
 return np.array([[sign*bound(sign*y,n,m,sign*z) for y,z in zip(v,c.T)] for sign in [1,-1]])
def run(bundle):
 S,U,truth,L,R,keys=bundle
 a=len(keys)
 W=np.array([v for q,v,g in U]);diff=W[:,L]-W[:,R]
 B0=np.array([bounds(*s) for s in S])
 ans={'hidden':len(U),'best':keys[truth.argmax()],'gap':float(np.diff(sorted(truth)[-2:])[0]/len(S))}
 if ans['gap']<1e-10:return None
 for mode in ['peak','sum','range','fixed','active','leader','hardest']:
  T=[[v.copy(),n,m,u.copy()] for v,n,m,u in S]
  available=np.ones(len(U),bool)
  B=B0.copy();total=B.sum(0)
  initial=None
  for step in range(len(U)+1):
   lo,hi=total
   assert (lo<=truth[L]-truth[R]+1e-8).all() and (hi>=truth[L]-truth[R]-1e-8).all()
   live=np.ones(a,bool);live[L[hi<-1e-10]]=False;live[R[lo>1e-10]]=False
   if live.sum()==1:
    assert live.argmax()==truth.argmax()
    ans[mode]=step;break
   if step==len(U):raise RuntimeError('unresolved')
   plausible=live[L]&live[R]
   if mode=='peak':s=W.max(1)
   elif mode=='sum':s=np.abs(diff).sum(1)
   elif mode=='range':s=np.ptp(W,axis=1)
   elif mode=='active':s=np.abs(diff[:,plausible]).sum(1)
   else:
    mid=np.zeros((a,a));mid[L,R]=(lo+hi)/2;mid-=mid.T.copy()
    lead=np.argmax(np.where(live,mid[:,live].sum(1),-np.inf))
    if initial is None:initial=lead
    focus=plausible&((L==lead)|(R==lead))
    if mode=='fixed':s=np.abs(diff[:,(L==initial)|(R==initial)]).sum(1)
    elif mode=='leader':s=np.abs(diff[:,focus]).sum(1)
    else:
     worst=np.argmin(np.where(focus,np.where(L==lead,lo,-hi),np.inf))
     s=np.abs(diff[:,worst])
   ix=int(np.where(available,np.round(s,11),-1).argmax())
   available[ix]=False
   q,_,g=U[ix];v,n,m,u=T[q]
   v+=g*u.pop(ix);T[q][1]+=int(g==1);T[q][2]+=int(g==2)
   total-=B[q];B[q]=bounds(*T[q]);total+=B[q]
 return ans
if __name__=='__main__':
 result=[];rng=np.random.default_rng(20261215)
 for ds,name in [('trec','trec-covid'),('touche','webis-touche2020')]:
  data=prepare(ds,name)
  for rate in [.5,'pool']:
   rr=[run(setup(data,rate,rng,i if rate=='pool' else None)) for i in range(8 if rate=='pool' else 30)]
   if rr[0] is None: print('tied',ds);break
   result.extend([dict(ds=ds,rate=rate,**r) for r in rr])
   print(ds,rate,rr[0]['best'],{k:round(float(np.mean([r[k] for r in rr])),2) for k in rr[0] if k!='best'},flush=True)
   json.dump(result,open('replication_replay.json','w'),indent=1)

