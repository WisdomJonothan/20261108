import json,gzip,numpy as np
x=json.load(gzip.open('scores.json.gz'))
rng=np.random.default_rng(1415)
means=[]; boot=0; points=[]
for ds,v in x.items():
 a={k:np.array([r[k] for r in v.values()]).mean(1) for k in next(iter(v.values()))}
 means.append([w.mean(0) for w in a.values()])
 g={k:w[:,2]-w[:,1] for k,w in a.items()}
 b=a['00']; s=b[:,3]
 contrasts={k:g[k]-g['00'] for k in g if k!='00'}
 contrasts.update(E5=(g['10']-g['00']+g['11']-g['01'])/2,BM=(g['01']-g['00']+g['11']-g['10'])/2,swap_local=a['01'][:,3]-s,swap_vs_B=a['11'][:,3]-a['11'][:,1],swap_B_dual=a['11'][:,3]-a['11'][:,0],best_vs_swap=a['01'][:,1]-s)
 mat=np.stack(list(contrasts.values()),1)
 points.append(mat.mean(0))
 n=len(v)
 boot=boot+np.vstack([mat[rng.integers(n,size=(200,n))].mean(1) for i in range(50)])/len(x)
print(list(x))
for k,z in zip(a,np.mean(means,0)):print(k,z.round(6))
for k,z in zip(contrasts,np.vstack([np.mean(points,0),np.percentile(boot,[2.5,97.5],axis=0),points]).T):print(k,z.round(6))
