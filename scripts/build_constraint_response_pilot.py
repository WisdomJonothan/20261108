"""Build train-only annotation candidates; never emit rewritten-query qrels."""
import argparse, hashlib, json
from pathlib import Path

SPECS = [
 ("travel", "184986_1178", "allow swimming after 7pm", "allow swimming before 7pm", "sensitivity", "Change only the requested time window in title and final question; retain the observed prohibition after 7pm. Safety-hours documents may answer both queries, so answer polarity is not itself a document-relevance reversal. Inspect contrast documents before assigning preference."),
 ("history", "72297_168", "between 1871 and 1935", "between 1935 and 1945", "sensitivity", "Change only the requested interval; retain the historical background. Bank of Canada issuance evidence may become more directly useful than pre-1935 payment histories. Verify full-period applicability and whether documents cover both intervals."),
 ("history", "79496_6", "1944", "1946", "sensitivity", "Postwar surplus-store evidence explicitly describes the 1945 transition. Hypothesis: it supports civilian availability more directly for 1946. Specific jerrycan availability and a competing document still require verification."),
 ("bitcoin", "122302_21", "2010", "2014", "sensitivity", "Gold passages describe early CPU mining. Moving the cutoff later potentially admits GPU/ASIC alternatives. Retrieve and verify such alternatives before assigning a direction; early CPU documents can remain relevant."),
 ("bitcoin", "98579_85", "2012", "2013", "invalid_premise_control", "This edits the stated date of the previous reset, rather than the information need. It is a deliberate control for date-token sensitivity; testnet/Signet explanatory evidence should largely retain relevance. Exclude from temporal-constraint-flip metrics."),
 ("law", "110164_812", "1967", "1968", "invariance", "Change the author death year only. The supplied U.S. publication-year evidence and U.K./U.S. distinction suggest stable document relevance. Verify that no selected passage depends on the exact death year; a question about full-period validity is not implied here."),
 ("law", "106290_825", "January 1, 2014", "January 1, 2015", "invariance", "Change the pardon start boundary consistently in both quoted occurrences. The question is whether undiscovered offenses inside the interval are covered, so general fixed-period pardon evidence should remain relevant. Do not label this a relevance reversal.")
]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',default=r'D:\RETECO');args=ap.parse_args();root=Path(args.root);data=root/'data'/'track1_tempo';out=root/'results'/'constraint_response_pilot';out.mkdir(exist_ok=True)
 selected=[]
 for domain,qid,old,new,kind,rationale in SPECS:
  records={}
  for fname in ['examples_train.jsonl','steps_train.jsonl']:
   for lineno,line in enumerate((data/domain/fname).open(encoding='utf8'),1):
    row=json.loads(line)
    if row['id']==qid:records[fname]=(lineno,row);break
  assert len(records)==2,(domain,qid)
  line_no,ex=records['examples_train.jsonl'];step_line,st=records['steps_train.jsonl'];q=ex['query'];assert old in q
  wanted=set(ex['gold_ids'])|{d for s in st['steps'] for d in s['gold_ids']};docs=[]
  for doc_line,line in enumerate((data/domain/'documents.jsonl').open(encoding='utf8'),1):
   d=json.loads(line)
   if d['id'] in wanted:
    docs.append({'doc_id':d['id'],'source_path':str(data/domain/'documents.jsonl'),'line':doc_line,'original_evidence':d['content'],'content_sha256':hashlib.sha256(d['content'].encode()).hexdigest(),'original_query_gold':d['id'] in ex['gold_ids'],'step_ids':[s['step_id'] for s in st['steps'] if d['id'] in s['gold_ids']],'modified_query_relevance':None})
  assert {x['doc_id'] for x in docs}==wanted
  selected.append({'pair_id':domain+'_'+qid,'domain':domain,'source_split':'official_train','query_id':qid,'source_query_path':str(data/domain/'examples_train.jsonl'),'source_query_line':line_no,'source_steps_path':str(data/domain/'steps_train.jsonl'),'source_steps_line':step_line,'query_original':q,'query_modified':q.replace(old,new),'edit':{'old':old,'new':new,'occurrences':q.count(old)},'candidate_type':kind,'expected_response_hypothesis':rationale,'expected_document_pair_preference':None,'verification':{'original_train_and_step_membership':'programmatically_verified','document_text_and_identifiers':'programmatically_verified','modified_question_coherence':'pending_human_review','modified_query_relevance':'unjudged','status':'candidate_not_evaluation_gold'},'steps':st['steps'],'evidence_documents':docs,'fixed_candidate_pool':{'status':'not_materialized','protocol':'Original-query dense top100 plus required contrast documents, identical for both variants; label added documents and report whether they were originally retrieved. Normalize both stages over the same fixed pool.'}})
 payload={'version':1,'purpose':'Annotation preparation, no model inference and no rewritten qrels','count':len(selected),'selection_bias':'Purposively chosen from official train; development diagnostics, not held-out generalization results','candidates':selected}
 (out/'candidates.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({'output':str(out/'candidates.json'),'candidates':len(selected),'verified_modified_labels':0,'documents':sum(len(x['evidence_documents']) for x in selected)}))
if __name__=='__main__':main()
