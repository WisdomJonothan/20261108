import json,math
from pathlib import Path
import numpy as np
R=Path(r'D:\RETECO');S=R/'results/server_review_20261116'
def run(p):
 out={}
 for l in p.read_text().splitlines():
  q,_,d,r,s,t=l.split();out.setdefault(q,[]).append((int(r),float(s),d))
 return {q:sorted(v) for q,v in out.items()}
def nd(ids,g):
 den=sum(1/math.log2(i+2) for i in range(min(10,len(g))))
 return sum((d in g)/math.log2(i+2) for i,d in enumerate(ids[:10]))/den if den else 0
arms=['title_ce','title_fusion','full_ce','full_fusion'];scores={a:{} for a in arms};frozen={};checks=[];zeros={a:{'recovered_pool_miss':0,'recovered_ranking_miss':0,'new_zero':0,'zero_count':0} for a in arms};maxerr=0;n=0;miss=0;rankmiss=0
for dom in sorted(p.name for p in (R/'data/track1_tempo').iterdir() if (p/'qrels_dev.txt').exists()):
 gold={}
 for l in (R/'data/track1_tempo'/dom/'qrels_dev.txt').read_text().splitlines():
  q,_,d,rel=l.split()
  if int(rel)>0:gold.setdefault(q,set()).add(d)
 qs=[json.loads(l)['id'] for l in (R/'data/track1_tempo'/dom/'examples_dev.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
 dense=run(R/'runs'/f'dense_mxbai_{dom}_dev.trec');fr=run(R/'runs'/f'sub_sft_e2bc_{dom}_dev.trec');frozen[dom]={q:nd([x[2] for x in fr.get(q,[])],gold.get(q,set())) for q in qs};n+=len(qs)
 for q in qs:
  if frozen[dom][q]==0:
   if set(x[2] for x in dense[q][:100])&gold.get(q,set()):rankmiss+=1
   else:miss+=1
 for a in arms:
  artifact=json.loads((S/'results'/f'fusion100_{a}_s17_20261115_dev_eval.json').read_text());scores[a][dom]={}
  for mode in ['ce','fused']:
   rr=run(S/'runs'/f'fusion100_{a}_s17_20261115_{dom}_dev_{mode}.trec');assert set(rr)==set(qs)
   for q in qs:
    ids=[x[2] for x in rr[q]];assert len(ids)==100 and len(set(ids))==100
    assert set(ids)==set(x[2] for x in dense[q][:100])
    v=nd(ids,gold.get(q,set()));maxerr=max(maxerr,abs(v-artifact['domains'][dom]['queries'][q][mode]))
    if mode=='fused':scores[a][dom][q]=v
  for q,v in scores[a][dom].items():
   old=frozen[dom][q]
   zeros[a]['zero_count']+=int(v==0);zeros[a]['new_zero']+=int(v==0 and old>0)
   if old==0 and v>0:
    pool=bool(set(x[2] for x in dense[q][:100])&gold.get(q,set()))
    zeros[a]['recovered_ranking_miss' if pool else 'recovered_pool_miss']+=1
out={'queries':n,'domains':len(frozen),'max_run_json_error':maxerr,'same_dense_top100_candidates_all_arms':True,'original_zero_queries':{'pool_miss':miss,'ranking_miss':rankmiss},'frozen_macro':float(np.mean([np.mean(list(v.values())) for v in frozen.values()])),'arms':{},'interpretation':['Single seed estimates conditional on trained checkpoints; query/domain bootstrap excludes training randomness.','Same candidate pool verifies ranking comparisons, but original recipe differs in loss, groups, split, text budget and training environment; differences versus frozen are deployment comparisons, not isolated fusion effects.','Current direct z-normalized fusion training regresses broadly; prioritize objective-scale and normalization-gradient diagnostics before further full training.','Full-question independent CE improves standalone ranking while fused ranking remains below title control: repeatable inversion is promising mechanism target.']}
for a in arms:
 ds=np.array([np.mean([v-frozen[d][q] for q,v in s.items()]) for d,s in scores[a].items()]);rng=np.random.default_rng(20261116);boot=ds[rng.integers(0,len(ds),(10000,len(ds)))].mean(1)
 out['arms'][a]={'macro':float(np.mean([np.mean(list(s.values())) for s in scores[a].values()])),'delta_vs_frozen':float(ds.mean()),'domain_bootstrap_ci95_vs_frozen':np.quantile(boot,[.025,.975]).tolist(),**zeros[a]}
(R/'results/fusion100_statistics_review.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
