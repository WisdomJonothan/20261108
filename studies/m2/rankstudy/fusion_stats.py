import gzip,json,numpy as np
x,y=[json.load(gzip.open(f+'.json.gz')) for f in ('scores','fusion')]
rng=np.random.default_rng(1415)
points=[];boot=0
for d,rows in x.items():
 def get(k):
  return np.array([(y[d][q][k] if len(k)==3 else r[k]) for q,r in rows.items()])[:,:,3]
 g=get('00');b=get('10');s=get('100');f=get('001')
 assert set(rows)==set(y[d]) and np.isfinite(g).all()
 mat=np.stack([g,s,f,b,s-g,f-g,b-s,b-f,(s-g+b-f)/2,(f-g+b-s)/2,get('110')-get('01'),get('011')-get('01')],-1)
 points.append(mat.mean(0))
 n=len(rows);m=mat.mean(1)
 boot+=np.vstack([m[rng.integers(n,size=(200,n))].mean(1) for i in range(50)])/3
for k,v in zip('global select final both select_diff final_diff final_after_select select_after_final select_avg final_avg localbm_select localbm_final'.split(),np.vstack([np.mean(points,(0,1)),np.percentile(boot,[2.5,97.5],axis=0),np.mean(points,1),np.mean(points,0)]).T):print(k,v.round(6))
