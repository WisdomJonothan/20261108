import sys,json,numpy as np
sys.path.insert(0,sys.argv[1]+'/scripts')
from selection_calibration import all_primary
from two_stage_selector import baseline_indices,stage1_indices,two_stage_indices,final_order
from truncation_mechanism import single_swap_pool
from depth_analysis_common import ndcg10
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
db=all_primary()
import gzip
m=json.load(gzip.open(sys.argv[2],'rt'))['datasets']
X=[];Y=[];D=[];C=[];V=[];P=[]
for ds in ['fiqa','nfcorpus','scifact']:
 a,b=[db[ds+'::'+k]['queries'] for k in ('bge','qwen')]
 assert set(a)==set(b)
 for q,r in a.items():
  assert r['docs']==b[q]['docs'] and r['rel']==b[q]['rel']
  def swap(k):
   return single_swap_pool(r,baseline_indices(r,k),'bm25_top')[0]
  pools=[swap(15),baseline_indices(r,15),stage1_indices(r,15),two_stage_indices(r),swap(10),swap(20)]
  d=np.array(r['dense']);f=[]
  for v in [d,(d-d.mean())/(d.std()+1e-10)]+[np.array([1/(19+m[x]) if x in m else 0 for x in r['docs']]) for m in (r['e5rank'],r['bmrank'])]:
   for ids in [list(range(10)),list(range(10,25)),*pools[:4]]:
    f.extend([v[ids].mean(),v[ids].std(),(v[ids]==0).mean()])
  f.extend(len(set(i)&set(j)) for i in pools for j in pools)
  def score(key,method):
   return np.mean([m[ds]['protocols'][key][rr][q][method] for rr in ('bge','qwen')])
  C.append([score('A','three_way_rrf_k15'),score('C','three_way_rrf_k15'),score('A','three_way_rrf_k25')])
  vv=[];pp=[]
  for t in [r,b[q]]:
   v=np.array(t['rerank'])[pools[0]];w=d[pools[0]]
   order=final_order(t,pools[0])
   vv.append([ndcg10(order[:10],r['rel']),ndcg10(r['docs'][:10],r['rel'])])
   pp.append([v.mean(),v.std(),v.max(),np.sort(v)[-1]-np.sort(v)[-2],np.corrcoef(v,w)[0,1],len(set(order[:10])&set(r['docs'][:10])),len(set(order[:3])&set(r['docs'][:3]))])
  V.append(vv);P.append(np.nan_to_num(pp))
  X.append(f);D.append(ds)
  Y.append([[ndcg10(final_order(t,p)[:10],r['rel']) for t in (r,b[q])] for p in pools])
 print(ds,len(a),flush=True)
X=np.array(X);Y=np.array(Y);D=np.array(D)
np.savez_compressed('expanded.npz',C=C,V=V,P=P,X=X,Y=Y,D=D)
