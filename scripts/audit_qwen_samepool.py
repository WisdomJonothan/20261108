import json,hashlib
from pathlib import Path
import numpy as np
from lib_reteco import read_trec_run,write_trec_run
from ir_metrics import ndcg_at_k
R=Path(__file__).resolve().parents[1];O=R/'results/qwen_samepool';O.mkdir(exist_ok=True)
report={'protocol_definitions':{'0.2313':'Qwen3-Reranker-0.6B standalone P(yes) official prompt protocol','0.2996':'Same Qwen scores plus dense, equal-weight per-query z fusion. Not a second Qwen text/prompt protocol.'},'differences_from_bge':['Qwen full cleaned question (not BGE title-only), no separate 256-token query cap.','Qwen document first 4000 characters, single sequence, max_len 2048 including scaffolding; BGE uses token windows and max pooling.','Qwen P(yes) versus BGE raw logit; rank-equivalent logit transform changes z fusion.','Qwen zero-shot versus fine-tuned BGE: this is cross-system replication, not controlled architecture attribution.'],'domains':{},'rrf_k':60,'tie_policy':'stable dense candidate order','normalization':'population std within identical dense top100; constant scores -> zeros'}
for data in sorted((R/'data/track1_tempo').iterdir()):
 if not data.is_dir():continue
 dom=data.name;qs={json.loads(l)['id'] for l in (data/'examples_dev.jsonl').read_text(encoding='utf8').splitlines()};A=read_trec_run(R/'runs'/f'dense_mxbai_{dom}_dev.trec');path=R/'runs'/f'rerank_qwen3_{dom}_dev.trec';B=read_trec_run(path);assert set(B)==qs
 gold={q:set() for q in qs}
 for l in (data/'qrels_dev.txt').read_text().splitlines():
  q,_,d,v=l.split()
  if float(v)>0:gold[q].add(d)
 metrics={};runs={k:{} for k in ['ce','dense','z_equal','rrf60']}
 for q in sorted(qs):
  rows=A[q][:100];ids=[r[2] for r in rows];sb={r[2]:r[1] for r in B[q]};assert len(sb)==len(B[q])==100 and set(ids)==set(sb),(dom,q)
  ds=np.array([r[1] for r in rows]);cs=np.array([sb[d] for d in ids]);assert np.isfinite(cs).all()
  def z(v):return (v-v.mean())/v.std() if v.std()>0 else np.zeros_like(v)
  cr=np.empty(len(ids),dtype=int);cr[np.argsort(-cs,kind='stable')]=np.arange(1,len(ids)+1)
  vals={'ce':cs,'dense':ds,'z_equal':z(cs)+z(ds),'rrf60':1/(60+cr)+1/(60+np.arange(1,len(ids)+1))};metrics[q]={}
  for k,s in vals.items():
   order=np.argsort(-s,kind='stable');ranked=[ids[i] for i in order];metrics[q][k]=ndcg_at_k(ranked,gold[q],10);runs[k][q]=[(ids[i],float(s[i])) for i in order]
 for k,run in runs.items():write_trec_run(str(O/f'{dom}_{k}.trec'),run,tag='qwen_audit_'+k)
 report['domains'][dom]={'queries':len(qs),'all_dense100_pools_match':True,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'metadata':json.loads(Path(str(path)+'.meta.json').read_text()),'macro_within_domain':{k:float(np.mean([v[k] for v in metrics.values()])) for k in runs},'per_query':metrics}
report['total_queries']=sum(d['queries'] for d in report['domains'].values());assert report['total_queries']==519 and len(report['domains'])==13
report['domain_macro']={k:float(np.mean([d['macro_within_domain'][k] for d in report['domains'].values()])) for k in ['ce','dense','z_equal','rrf60']}
report['rerun_required_for_samepool_score_comparison']=False
report['matched_text_rerun_note']='A BGE-matched window/query Qwen variant requires a new runner; existing run_qwen3_rerank.py has no q_mode/window pooling flags. Do not claim --max-len alone matches BGE.'
report['reproduction_command']='python scripts/audit_qwen_samepool.py'
(O/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf8');print(report['domain_macro'])
