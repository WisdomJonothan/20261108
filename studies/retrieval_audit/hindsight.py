"""Hindsight only. Minimize disclosures for a strict winner given the true hidden grades.
Saturated queries contribute a linear term per entry. For each other query choose one
subset of entries via a one-hot constraint, using its exact worst-case vector.
"""
import itertools, json
from pathlib import Path
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
from replication import setup, bounds, prepare
from audit import ideal
from impact import bound

def oracle(bundle):
 S,U,truth,L,R,keys=bundle
 w=truth.argmax()
 ix=np.flatnonzero((L==w)|(R==w))
 sgn=np.where(L[ix]==w,1,-1)
 tier=np.zeros(len(ix))
 gain=[];cost=[];group=[];nblock=0;choices=[]
 for v,n,m,u in S:
  val=v[ix]*sgn
  c={k:d[ix]*sgn for k,d in u.items()}
  if not c:
   tier+=val/ideal(n,m)
  elif m>=10:
   tier+=val/ideal(n,m)
   for k,z in c.items():
    worst=2*np.minimum(z,0.)
    tier+=worst/ideal(n,m)
    gain.append((U[k][2]*z-worst)/ideal(n,m));cost.append(1);group.append(-1);choices.append([k])
  else:
   assert len(c)<=13
   for size in range(len(c)+1):
    for chosen in itertools.combinations(c,size):
     rest=c.copy();p=val.copy();a,b=n,m
     for k in chosen:
      g=U[k][2];p+=g*rest.pop(k);a+=int(g==1);b+=int(g==2)
     if rest: z=np.array([bound(x,a,b,t) for x,t in zip(p,np.stack(list(rest.values())).T)])
     else:z=p/ideal(a,b)
     gain.append(z);cost.append(size);group.append(nblock);choices.append(chosen)
   nblock+=1
 M=np.array(gain).T
 G=(np.arange(nblock)[:,None]==np.array(group)).astype(float)
 # Rescale feasibility to separate the strict positive threshold from solver tolerance.
 scale=1e5
 constraints=LinearConstraint(csr_matrix(np.vstack([M*scale,G])),
    np.r_[(1.01e-10-tier)*scale,np.ones(nblock)],
    np.r_[np.full(len(ix),np.inf),np.ones(nblock)])
 opt=milp(np.array(cost,dtype=float),integrality=1,bounds=Bounds(0,1),constraints=constraints,
          options={'mip_rel_gap':0.0,'time_limit':6.0})
 if opt.x is None:raise RuntimeError(opt.message)
 reveal={k for j in np.flatnonzero(opt.x>.5) for k in choices[j]}
 assert len(reveal)==round(opt.fun)
 check=np.zeros(len(ix))
 for v,n,m,u in S:
  d=v.copy();y=u.copy()
  for k in set(u)&reveal:
   g=U[k][2];d+=g*y.pop(k);n+=int(g==1);m+=int(g==2)
  lo,hi=bounds(d,n,m,y)
  check+=np.where(sgn==1,lo[ix],-hi[ix])
 assert np.min(check)>1e-10,(np.min(check),opt.message)
 return dict(known_labels_cost=len(reveal),lower_bound=int(np.ceil(opt.mip_dual_bound-1e-6)),verified_margin=float(np.min(check)/len(S)))

if __name__=='__main__':
 rng=np.random.default_rng(20261215)
 original=json.loads(Path('replication_replay.json').read_text())
 result=[]
 for ds in ['trec','touche']:
  data=prepare(ds)
  for rate in [.5,'pool']:
   rows=[]
   for i in range(8 if rate=='pool' else 30):
    bundle=setup(data,rate,rng,i if rate=='pool' else None)
    r=original[len(result)]
    assert r['ds']==ds and r['rate']==rate and r['hidden']==len(bundle[1])
    o=oracle(bundle)
    assert o['lower_bound']<=min(r[k] for k in ('fixed','sum','active','leader','hardest'))
    rows.append({**r,**o,'index':i});result.append(rows[-1])
   print(ds,rate,{k:round(np.mean([r[k] for r in rows]),3) for k in ('hidden','fixed','leader','hardest','lower_bound','known_labels_cost')},'solved',sum(r['lower_bound']==r['known_labels_cost'] for r in rows),flush=True)
   Path('hindsight_replay.json').write_text(json.dumps(result,indent=1))

