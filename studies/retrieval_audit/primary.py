"""Top-10 sensitivity audit. This never estimates the probability of missing labels."""
import json
from pathlib import Path
import numpy as np
from audit import D,solve
import collections

def load():
 rows=[]
 for i,(ds,counts,grades,ranks) in enumerate(json.loads(Path('primary_numeric.json').read_text())):
  n,m=counts
  rel={j:g for j,g in enumerate(grades) if g}
  rel.update({-(j+1):1 if j<n else 2 for j in range(n+m)})
  rows.append(dict(ds=ds,q=i,rel=rel,ranks=ranks))
 return rows

if __name__=='__main__':
 X=load()
 assert collections.Counter(x['ds'] for x in X)=={'fiqa':648,'nfcorpus':323,'scifact':300}
 scores={};out={}
 for k in ['dual','swap','dense','stage']:
  vals=collections.defaultdict(list)
  for x in X:
   d=sum(v*w for v,w in zip(sorted(x['rel'].values(),reverse=True),D))
   vals[x['ds']].append(sum(sum(v*x['rel'].get(q,0) for q,v in zip(rank,D)) for rank in x['ranks'][k])/(2*d))
  scores[k]=float(np.mean([np.mean(v) for v in vals.values()]))
  if k=='dual': base=vals
  if k=='swap':
   deltas=np.concatenate([np.subtract(v,base[ds]) for ds,v in vals.items()])
   out['win_loss_tie']=[int((deltas>1e-10).sum()),int((deltas< -1e-10).sum()),int((np.abs(deltas)<=1e-10).sum())]
 out['scores']=scores
 for b in ['dual','dense','stage']:
  for graded in [False,True]:
   r=solve(X,'swap',b,graded)
   assert abs(r['delta']-(scores['swap']-scores[b]))<1e-12
   out['swap-'+b+'-'+str(graded)]={k:v for k,v in r.items() if k!='lower'}
   print(b,graded,r['k'],r['before'],r['after'])
 assert out['win_loss_tie']==[141,104,1026]
 Path('primary_replay.json').write_text(json.dumps(out,indent=1))

