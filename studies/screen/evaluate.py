import numpy as np,json
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
z=np.load('expanded.npz');X,Y,D=[z[k] for k in 'XYD']
assert len(X)==1271
rng=np.random.default_rng(1215)
from scipy.optimize import milp,LinearConstraint,Bounds
from scipy.sparse import kron,eye,csr_matrix,vstack
res={}
C,V,P=z['C'],z['V'],z['P'];orig=X
for name,y in [('pool',C[:,:2]),('pool_vs_depth',C[:,[2,1]]),('veto_bge',V[:,0]),('veto_qwen',V[:,1]),('flex',Y.mean(2)[:,[0,4,5]]),('width',Y.mean(2)[:,[0,4,5]]),('selector',Y.mean(2)[:,:4]),('model',Y[:,0]),('joint',Y[:,:4].reshape(len(Y),8))]:
 X=np.column_stack((orig,P[:,int(name=="veto_qwen")])) if name.startswith("veto") else orig
 rows=[];boot=0;out={}
 for ds in np.unique(D):
  mask=D==ds;t=y[mask];n=len(t)
  def pick(p):
   if name=='flex':
    A=vstack([kron(eye(n),np.ones((1,3))),csr_matrix(np.tile([0,-1,1],n))])
    b=np.r_[np.ones(n),0]
    sol=milp(-p.ravel(),integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,b,b),options={'mip_rel_gap':0})
    assert sol.success
    j=sol.x.reshape(n,3).argmax(1)
    assert sum(j==1)==sum(j==2)
    return t[np.arange(n),j]
   if name!='width':return t[np.arange(n),p.argmax(1)]
   ix=np.argsort((p[:,2]-p[:,1])[:2*(n//2)],kind='stable')
   v=t[:,0].copy()
   v[ix[:n//2]]=t[ix[:n//2],1];v[ix[n//2:]]=t[ix[n//2:],2]
   return v
  train=y[~mask];base=t[:,0] if name in ['width','flex'] else t[:,np.argmax(train.mean(0))]
  vals=[base,pick(t)]
  for alg in [make_pipeline(StandardScaler(),Ridge(alpha=1000)),ExtraTreesRegressor(n_estimators=160,min_samples_leaf=30,random_state=12,n_jobs=2)]:
   alg.fit(X[~mask],train-train[:,:1]);vals.append(pick(alg.predict(X[mask])))
  mat=np.stack(vals,1)
  out[ds]=dict(fixed=t.mean(0).tolist(),scores=mat.mean(0).tolist())
  rows.append(mat.mean(0))
  diff=mat[:,1:]-base[:,None]
  boot+=np.vstack([diff[rng.integers(n,size=(200,n))].mean(1) for _ in range(50)])/3
 mean=np.mean(rows,0);ci=np.quantile(boot,[.025,.975],axis=0)
 print(name,mean.round(6),(mean[1:]-mean[0]).round(6),ci.round(6),flush=True)
 res[name]=dict(by_domain=out,mean=mean.tolist(),ci=ci.tolist())
json.dump(res,open('expanded_results.json','x'),indent=2)
