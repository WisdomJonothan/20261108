import gzip,json,numpy as np
from pathlib import Path
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
x=read('corrected.json.gz')
old=read(Path(__file__).resolve().parents[3]/'results/analysis/m2_protocol_controls_20261216.json.gz')
m=['two_way_rrf_k15','three_way_rrf_k15','two_stage_k15']
for p in 'ABCD':
 for y in [old,x]:print(p,[round(y['macro'][p][k]['macro'],7) for k in m])
rng=np.random.default_rng(20261215)
boot=np.zeros((10000,9))
point=[]
for ds,d in x['datasets'].items():
 def col(p,k):return np.array(d['aggregate'][p][m[k]]['qid_scores_reranker_avg'])
 gaps=[col(p,2)-col(p,1) for p in 'ABCD']
 a,b,c,e=gaps
 z=np.stack(gaps+[b-a,e-c,e-a,(e-c)-(b-a),col('B',2)-col('A',2)],1)
 point.append(z.mean(0))
 for i in range(0,len(boot),200):boot[i:i+200]+=z[rng.integers(len(z),size=(200,len(z)))].mean(1)/3
for n,stats in zip(['A','B','C','D','B-A','D-C','D-A','interaction','stageB-stageA'],np.vstack([np.mean(point,0),np.percentile(boot,[2.5,97.5],axis=0)]).T):print(n,stats.round(7))
