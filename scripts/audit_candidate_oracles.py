"""Candidate-set diagnosis; gold is used only after candidate construction."""
import json,math,hashlib
from pathlib import Path
from collections import defaultdict
R=Path(r'D:\RETECO')
def run(p):
 rows=defaultdict(list)
 for line in p.read_text().splitlines():
  q,_,d,r,s,t=line.split();rows[q].append((int(r),d))
 out={q:[d for _,d in sorted(v)] for q,v in rows.items()}
 assert all(len(v)==len(set(v)) for v in out.values()),str(p)
 return out
def rr(a,b,n=100):
 out=[];seen=set()
 for i in range(max(len(a),len(b))):
  for seq in [a,b]:
   if i<len(seq) and seq[i] not in seen:out.append(seq[i]);seen.add(seq[i])
   if len(out)==n:return out
 return out
def metrics(pool,g):
 hit=len(set(pool)&g);den=sum(1/math.log2(i+2) for i in range(min(10,len(g))))
 return {'oracle_ndcg10':sum(1/math.log2(i+2) for i in range(min(10,hit)))/den if den else 0,'recall':hit/len(g) if g else 0,'no_positive':int(hit==0),'gold_count':len(g),'hits':hit,'pool_size':len(pool)}
def aggregate(rows):
 return {k:sum(x[k] for x in rows)/len(rows) for k in ['oracle_ndcg10','recall','no_positive','pool_size']}
out={'protocol':'Dense prefixes 100/300/1000. Supplemental 100-budget round robin: dense rank1 then BM25 rank1 then dense rank2 etc; deduplicate and stop at100; no qrels used in selecting candidates. No oracle reordering is exported.','metric_definition':'Binary qrels; oracle nDCG10 uses min(10,retrieved positives) ideal positions divided by min(10,all positives) IDCG. Recall averaged over queries within domain, then equal domains.','dense':{},'supplemental_partial_domain':{},'gold_audit':{},'per_query':{}}
domains=sorted(p for p in (R/'data/track1_tempo').iterdir() if (p/'qrels_dev.txt').exists())
for dp in domains:
 d=dp.name;gold=defaultdict(set);p=dp/'qrels_dev.txt';rels=set()
 for line in p.read_text().splitlines():
  q,_,doc,rel=line.split();rels.add(int(rel))
  if int(rel)>0:gold[q].add(doc)
 ids=[json.loads(l)['id'] for l in (dp/'examples_dev.jsonl').read_text(encoding='utf-8').splitlines()]
 assert len(ids)==len(set(ids)) and set(ids)==set(gold) and rels<={0,1}
 dense=run(R/'runs'/f'dense_mxbai_{d}_dev.trec');assert set(ids)==set(dense)
 assert all(len(dense[q])>=1000 for q in ids)
 out['gold_audit'][d]={'queries':len(ids),'positive_pairs':sum(map(len,gold.values())),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'all_queries_have_positive_qrels':True}
 out['per_query'][d]={}
 for n in [100,300,1000]:
  rows={q:metrics(dense[q][:n],gold[q]) for q in ids};out['per_query'][d][str(n)]=rows
  out['dense'].setdefault(str(n),{'per_domain':{}})['per_domain'][d]={**aggregate(list(rows.values())),'n':len(ids),'zero_queries':sum(v['no_positive'] for v in rows.values())}
 for bp in sorted((R/'runs').glob(f'*bm25*_{d}_dev.trec')):
  bm=run(bp); key=bp.name.replace(f'_{d}_dev.trec','')
  if set(bm)!=set(ids):
   out['supplemental_partial_domain'].setdefault(key,{'per_domain':{}})['per_domain'][d]={'skipped':'query IDs mismatch'};continue
  rows=[metrics(rr(dense[q],bm[q]),gold[q]) for q in ids]
  out['supplemental_partial_domain'].setdefault(key,{'per_domain':{}})['per_domain'][d]={**aggregate(rows),'n':len(ids),'zero_queries':sum(v['no_positive'] for v in rows),'recovered_dense100_zeros':sum(out['per_query'][d]['100'][q]['no_positive'] and not v['no_positive'] for q,v in zip(ids,rows)),'new_zeros':sum(not out['per_query'][d]['100'][q]['no_positive'] and v['no_positive'] for q,v in zip(ids,rows))}
assert len(domains)==13 and sum(v['queries'] for v in out['gold_audit'].values())==519
for v in out['dense'].values():
 v['domain_macro']=aggregate(list(v['per_domain'].values()));v['total_zero_queries']=sum(x['zero_queries'] for x in v['per_domain'].values())
out['supplemental_scope']='Available BM25 runs cover only subsets: report per domain; do not compare partial-domain means with 13-domain macro. No BM25QS run located by filename search.'
(R/'results/candidate_oracle_audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k not in ['per_query','gold_audit']},indent=2))
