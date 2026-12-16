import numpy as np,json
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
threadpool_limits(2)
z=np.load('expanded.npz');X,D,Y=z['X'],z['D'],z['Y']
texts,groups,ids=json.load(open('private_queries.json'))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from scipy.sparse import hstack,csr_matrix
texts=[x[7:] for x in texts]
out={}
for mode in ['within','transfer']:
 folds=[];domains=np.unique(D)
 for ds in domains:
  ix=np.where(D==ds)[0]
  if mode=='transfer':folds.append((np.where(D!=ds)[0],ix))
  else:
   for tr,te in KFold(5,shuffle=True,random_state=1216).split(ix):
    test=ix[te];ban=set(k for i in test for k in groups[i]);dup={texts[i] for i in test}
    train=np.array([j for j in ix[tr] if not ban.intersection(groups[j]) and texts[j] not in dup])
    folds.append((train,test))
 print(mode,[len(t) for t,_ in folds],flush=True)
 for task,y in [('model',Y[:,0]),('joint',Y[:,:4].reshape(len(D),8))]:
  pred=np.full((len(D),7),np.nan)
  for tr,te in folds:
   S=StandardScaler().fit(X[tr]).transform(X)/np.sqrt(X.shape[1])
   pred[te,0]=y[te,1]
   pred[te,1]=y[te,y[tr].mean(0).argmax()]
   t=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True).fit([texts[j] for j in tr]).transform(texts)
   E=normalize(TruncatedSVD(n_components=64,random_state=1216).fit(t[tr]).transform(t))
   for i,x in enumerate([S,E,np.column_stack([S,E]),t,hstack([csr_matrix(S),t],format="csr")]):
    p=Ridge(alpha=10,solver='lsqr',tol=1e-7).fit(x[tr],y[tr]-y[tr,:1]).predict(x[te])
    pred[te,2+i]=y[te,p.argmax(1)]
  assert np.isfinite(pred).all()
  rng=np.random.default_rng(1216)
  scores=[];boot=0
  for ds in domains:
   v=pred[D==ds];scores.append(v.mean(0))
   diff=np.c_[v[:,1:]-v[:,:1],v[:,4]-v[:,2],v[:,6]-v[:,2]]
   boot+=np.vstack([diff[rng.integers(len(v),size=(200,len(v)))].mean(1) for _ in range(50)])/3
  m=np.mean(scores,0);ci=np.quantile(boot,[.025,.975],axis=0)
  print(task,m.round(6),ci[:,[3,5,6,7]].round(6),flush=True)
  out[mode+'_'+task]=dict(mean=m.tolist(),intervals=ci.tolist(),by_domain=dict(zip(domains,np.array(scores).tolist())),train_sizes=[len(t) for t,_ in folds])
json.dump(out,open('lexical_results.json','x'),indent=2)