"""Fixed datasets, paired query resampling. Two rerankers stay together throughout."""
import numpy as np, json
from pathlib import Path
from primary import load
from audit import score
rng=np.random.default_rng(20261215)
X=load()
est=np.zeros((20000,3))
for ds in ['fiqa','nfcorpus','scifact']:
    a=np.array([[score(x,'swap',b,{}) for b in ['dual','dense','stage']] for x in X if x['ds']==ds])
    for i in range(0,len(est),250):
        ix=rng.integers(0,len(a),size=(250,len(a)))
        est[i:i+250]+=a[ix].mean(axis=1)/3
ci={b:np.quantile(v,[.025,.975]).tolist() for b,v in zip(['dual','dense','stage'],est.T)}
print(ci)
Path('intervals_replay.json').write_text(json.dumps(ci,indent=1))
