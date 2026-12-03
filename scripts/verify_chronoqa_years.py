"""Replay the ChronoQA ranking metrics and record which relevant articles moved."""
from collections import Counter
import json
from statistics import mean

import pytrec_eval

from conditional_residual_retrieval import load
from grade_chronoqa_years import PREDICTIONS, PUBLIC, VIEWS
from score_query_fusion_ce import digest


def main():
    predicted=load(PREDICTIONS)
    result=load(PUBLIC/'chronoqa_year_results_20261203.json.gz')
    assert digest(predicted['rows'])==predicted['sha256']==result['prediction_sha256']
    judged={r['qid']:r for r in result['rows'] if r['published_urls']>0}
    qrels={q:{d:1 for d in r['positive_ids']} for q,r in judged.items()}
    evaluator=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut.10','recall.100'})
    errors=[]
    movements={}
    for stage,key in [('dense','full_dense'),('fused','fused')]:
        arms={}
        for view in VIEWS:
            ranks={r['qid']:r['views'][view][key] for r in predicted['rows'] if r['qid'] in qrels}
            run={q:{doc:-float(i) for i,doc in enumerate(ids)} for q,ids in ranks.items()}
            actual=evaluator.evaluate(run)
            assert actual.keys()==qrels.keys()
            for q,row in actual.items():
                scores=judged[q]['metrics']
                errors.extend([abs(row['ndcg_cut_10']-scores[stage+'/'+view+'/ndcg']),
                               abs(row['recall_100']-scores[stage+'/'+view+'/recall100'])])
            arms[view]=ranks
        out={}
        for other in ('original','appended','wrong'):
            transfers=Counter()
            per_q=[]
            for q in qrels:
                a=set(arms['resolved'][q][:10]);b=set(arms[other][q][:10])
                gold=set(qrels[q])
                transfers.update(positive_additions=len((a-b)&gold),positive_losses=len((b-a)&gold),
                                 top10_membership_changed=int(a!=b))
                row=judged[q]['metrics']
                per_q.append(row[stage+'/resolved/ndcg']-row[stage+'/'+other+'/ndcg'])
            transfers.update(queries_up=sum(v>1e-12 for v in per_q),queries_down=sum(v< -1e-12 for v in per_q))
            out[other]=dict(transfers,paired_mean=mean(per_q))
        movements[stage]=out
    peak=max(errors)
    assert peak<1e-12
    path=PUBLIC/'chronoqa_year_verification_20261203.json'
    path.write_text(json.dumps(dict(questions=len(qrels),metric_error=peak,metric_values_checked=len(errors),
                                   predictions=predicted['sha256'],resolved_vs=movements),indent=2)+'\n',encoding='utf8')
    print('ChronoQA independent metric agreement',peak,movements)


if __name__=='__main__':
    main()
