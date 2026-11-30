import json,hashlib
from pathlib import Path
root=Path(r"D:\RETECO");out=root/'results'/'constraint_response_pilot'
x=json.loads((out/'candidates.json').read_text(encoding='utf8'));review=json.loads((out/'review.json').read_text(encoding='utf8'));reviews={a['pair_id']:a for a in review['candidates']}
for a in x['candidates']:
 q=a['query_original'];a['official_query_original']=q;a['review_v1']=reviews[a['pair_id']];a['version']=2
 if a['query_id']=='184986_1178':a['query_modified']=q.replace('allow swimming after 7pm','allow swimming between 9am and 7pm');a['candidate_type']='answer_change_shared_evidence'
 if a['query_id']=='72297_168':
  base='What did Canadians commonly use to pay for goods or services between START and END? The Canadian dollar was established as national currency in 1871 and the Bank of Canada first issued notes in 1935. During the requested interval, how did commercial-bank notes, government notes and foreign currencies coexist?'
  a['query_original']=base.replace('START','1871').replace('END','1935');a['query_modified']=base.replace('START','1935').replace('END','1945');a['candidate_type']='evidence_scope_sensitivity'
 if a['query_id']=='110164_812':
  q='Consider a hypothetical book first published in the United Kingdom in 1927. Its author died in 1967. As of January 1, 2025, what rules determine whether this original edition is in the public domain in the United States? Consider the publication year and country, distinguish U.S. and foreign copyright terms, and exclude later translations and new editorial additions.'
  a['query_original']=q;a['query_modified']=q.replace('1967','1968');a['candidate_type']='hypothetical_invariance'
 if a['query_id']=='106290_825':
  q='Consider a hypothetical U.S. presidential pardon issued on December 2, 2024 for federal offenses committed between January 1, 2014 and December 1, 2024. Could it cover offenses committed within that period but discovered only after the pardon was issued? Discuss the scope and legal uncertainty of a pardon for unspecified offenses. This is a hypothetical example, not a quotation of a real pardon.'
  a['query_original']=q;a['query_modified']=q.replace('January 1, 2014','January 1, 2015');a['candidate_type']='hypothetical_invariance'
 a['verification']['modified_query_relevance']='unjudged_pending_second_review';a['verification']['status']='revised_candidate_not_gold'
 a['fixed_candidate_pool']={'status':'materialized_evidence_only','doc_ids':[d['doc_id'] for d in a['evidence_documents']],'pool_type':'small_evidence_pool_not_dense_top100','same_pool_for_both_variants':True,'limitation':'Score response feasibility only; all source documents are official train evidence; pool is relevance-enriched.'}
 a['edit']={'representation':'Compare query_original and query_modified; official_query_original is retained separately.'}
x['version']=2;x['supplementary_search']={'scope':'all bitcoin official step-train evidence documents','predicate':'2011/2012/2013 plus cgminer/pool/GPU/ASIC','hits':0,'conclusion':'No added mining contrast document found under this specific search; broader official-corpus scan is pending.'}
(out/'candidates_v2.json').write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
with (out/'ce_response_input_v2.jsonl').open('w',encoding='utf8') as f:
 for a in x['candidates']:
  pool=a['fixed_candidate_pool']['doc_ids'];ph=hashlib.sha256(json.dumps(pool).encode()).hexdigest()
  for variant,key in [('original','query_original'),('modified','query_modified')]:
   for d in a['evidence_documents']:
    f.write(json.dumps({'pair_id':a['pair_id'],'query_id':a['query_id'],'variant':variant,'query':a[key],'doc_id':d['doc_id'],'document':d['original_evidence'],'pool_sha256':ph,'pool_doc_ids':pool,'relevance':None,'candidate_type':a['candidate_type']},ensure_ascii=False)+'\n')
print(json.dumps({'pairs':len(x['candidates']),'ce_inputs':sum(len(a['evidence_documents'])*2 for a in x['candidates']),'verified_preference_pairs':0}))
