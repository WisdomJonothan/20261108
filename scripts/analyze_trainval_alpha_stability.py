"""Train-heldout alpha stability only. No official dev inputs."""
import argparse,json
from pathlib import Path
import numpy as np
from ir_metrics import ndcg_at_k
ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--split',type=Path,default=Path('results/fusion100_split.json'));ap.add_argument('--bootstrap',type=int,default=2000);ap.add_argument('--seed',type=int,default=20261118);a=ap.parse_args()
p=json.loads(a.input.read_text());assert p['split']=='train_heldout';rows=p['rows'];sp=json.loads(a.split.read_text())['eval'];assert len(rows)==214 and {(r['domain'],r['qid']) for r in rows}=={(d,q) for d,v in sp.items() for q in v}
alphas=np.arange(11)/10;z=lambda x:(x-x.mean())/max(x.std(),1e-8)
def choose(v):return min(range(11),key=lambda i:(-float(v[i]),abs(float(alphas[i])-.5),float(alphas[i])))
tables={};ids={}
for d in sp:
 rr=sorted([r for r in rows if r['domain']==d],key=lambda r:r['qid']);vals=[];ids[d]=[r['qid'] for r in rr]
 for r in rr:
  ce=np.asarray(r['ce']);de=np.asarray(r['dense']);assert len(ce)==len(de)==len(r['docs'])==100 and np.isfinite(ce).all() and np.isfinite(de).all()
  vals.append([float(ndcg_at_k([r['docs'][i] for i in np.argsort(-(alpha*z(ce)+(1-alpha)*z(de)),kind='stable')],r['gold'],10)) for alpha in alphas])
 tables[d]=np.asarray(vals)
assert len(tables)==13
means={d:t.mean(0) for d,t in tables.items()};curve=np.mean(list(means.values()),axis=0);rng=np.random.default_rng(a.seed);counts=np.zeros(11,int)
for _ in range(a.bootstrap):
 m=np.mean([t[rng.integers(len(t),size=len(t))].mean(0) for t in tables.values()],axis=0);counts[choose(m)]+=1
lodo={}
for d,t in tables.items():
 fit=np.mean([v for k,v in means.items() if k!=d],axis=0);i=choose(fit);lodo[d]={'selected_alpha':float(alphas[i]),'fit_12_domain_macro':float(fit[i]),'heldout_domain_ndcg':float(means[d][i]),'heldout_domain_half':float(means[d][5]),'n':len(t)}
# Two stratified folds; singleton domains are training-only and explicitly excluded from crossfit evaluation.
folds={};singletons=[]
for d,t in tables.items():
 if len(t)<2:singletons.append(d);continue
 order=rng.permutation(len(t));f=np.empty(len(t),int);f[order]=np.arange(len(t))%2;folds[d]=f
cross=[]
for held in [0,1]:
 fit=[]
 for d,t in tables.items():fit.append(t.mean(0) if d in singletons else t[folds[d]!=held].mean(0))
 m=np.mean(fit,axis=0);i=choose(m);ev={d:{'n':int((f==held).sum()),'selected':float(tables[d][f==held,i].mean()),'half':float(tables[d][f==held,5].mean())} for d,f in folds.items()};cross.append({'heldout_fold':held,'alpha':float(alphas[i]),'domains':ev})
pooled={d:{k:sum(f['domains'][d][k]*f['domains'][d]['n'] for f in cross)/len(tables[d]) for k in ['selected','half']} for d in folds}
out={'tag':p['tag'],'seed':a.seed,'protocol':'Train heldout only. Bootstrap conditions on fixed checkpoints and resamples queries within each of 13 domains. LODO tests transfer to an unseen domain, not same-domain query selection. Two-fold stratification tests query transfer within represented domains; singleton domains train-only. Internal214 already selected checkpoints, so these are conditional diagnostics rather than untouched validation.','grid':alphas.tolist(),'full_validation_curve':curve.tolist(),'full_validation_alpha':float(alphas[choose(curve)]),'bootstrap':{'replicates':a.bootstrap,'selection_counts':counts.tolist(),'selection_probabilities':(counts/a.bootstrap).tolist(),'singleton_domains_have_no_resampling_variation':[d for d,t in tables.items() if len(t)==1]},'leave_one_domain_out':lodo,'crossfit':{'folds':cross,'singleton_domains_excluded_from_evaluation':singletons,'pooled_domains':pooled,'macro':{k:float(np.mean([v[k] for v in pooled.values()])) for k in ['selected','half']}},'per_query_curves':{d:{q:tables[d][i].tolist() for i,q in enumerate(ids[d])} for d in tables},'interpretation':'Broad bootstrap alpha distribution or large LODO changes identify selection sensitivity for this checkpoint. Compare these curves across checkpoint seeds on matching queries to examine model changes; bootstrap alone does not measure training-seed variability.'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(json.dumps({'alpha':out['full_validation_alpha'],'counts':counts.tolist(),'crossfit':out['crossfit']['macro']}))
