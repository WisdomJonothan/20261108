"""Inventory unused official training questions without accessing dev labels."""

import argparse
import hashlib
import json
from pathlib import Path

from lib_reteco import load_examples, load_qrels, read_trec_run
from replay_query_fusion_objectives import read
from train_step_query_adapter import DOMAINS, HELD


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','data','runs','output'):cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    prepared=read(args.prepared/'prepared.json.gz')
    fitted={(r['domain'],r['qid']) for r in prepared['fit_rows']}
    domains={};eligible=[];excluded=[]
    for domain in DOMAINS:
        folder=args.data/domain
        qids,_=load_examples(folder,'train');labels=load_qrels(folder,'train')
        runs=read_trec_run(args.runs/f'dense_mxbai_{domain}_train.trec')
        counts=dict(official_questions=len(qids),current_fit=0,with_positive_qrels=0,
                    with_positive_in_dense100=0,eligible_complete128_pool=0,no_positive_qrels=0,
                    missing_dense_run=0,union_over128=0,short_candidate_list=0,max_union_gold_dense100=0)
        for qid in qids:
            counts['current_fit']+=(domain,qid) in fitted
            gold={d for d,v in labels.get(qid,{}).items() if v>0}
            if not gold:counts['no_positive_qrels']+=1;continue
            counts['with_positive_qrels']+=1
            if qid not in runs:counts['missing_dense_run']+=1;continue
            ranked=[d for _,_,d in runs[qid]];top=set(ranked[:100]);union=top|gold
            counts['with_positive_in_dense100']+=bool(top&gold)
            counts['max_union_gold_dense100']=max(counts['max_union_gold_dense100'],len(union))
            if len(union)>128:
                counts['union_over128']+=1
                excluded.append({'domain':domain,'qid':qid,'reason':'full dense100 plus all positives exceeds128',
                                 'positive_documents':len(gold),'union_documents':len(union)})
                continue
            if len(set(ranked)|gold)<128:counts['short_candidate_list']+=1;continue
            counts['eligible_complete128_pool']+=1
            eligible.append({'domain':domain,'qid':qid,'in_current_fit':(domain,qid) in fitted})
        counts['source_sha256']={name:hashlib.file_digest((folder/name).open('rb'),'sha256').hexdigest()
                                 for name in ('examples_train.jsonl','qrels_train.txt')}
        domains[domain]=counts
    totals={k:sum(v[k] for v in domains.values()) for k in next(iter(domains.values()))
            if k not in ('source_sha256','max_union_gold_dense100')}
    output={'role':'official train-only data inventory; no fitting, dev evaluation or new external labels',
            'original_fit_sha256':prepared['fit_sha256'],'domains':domains,'totals':totals,
            'eligible_manifest':eligible,'excluded_pool_budget_manifest':excluded,'potential_fold_fit_questions':
            {str(f):sum(r['domain'] not in held for r in eligible) for f,held in enumerate(HELD)},
            'all_current_fit_eligible':fitted<={(r['domain'],r['qid']) for r in eligible}}
    args.output.write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'totals':totals,'folds':output['potential_fold_fit_questions'],
                      'all_current_fit_eligible':output['all_current_fit_eligible']},indent=2))


if __name__=='__main__':main()
