"""Independently replay every reported cutoff-arm nDCG with pytrec_eval."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytrec_eval

from conditional_residual_retrieval import load, file_sha
from evaluate_fixed_pool_cutoff import PUBLIC, frozen_path
from score_query_fusion_ce import digest


def main(root):
    judged=load(PUBLIC/'fixed_pool_cutoff_results_20261203.json.gz')
    report={}
    for name in ('native','scifact'):
        packet=load(frozen_path(name))
        records=judged['datasets'][name]
        assert digest(packet['rows'])==records['rank_sha256']==packet['sha256']
        domain_report={}
        maximum=0.
        for d in sorted({r['domain'] for r in packet['rows']}):
            rows=[r for r in packet['rows'] if r['domain']==d]
            reference={r['qid']:r['metrics'] for r in records['rows'] if r['domain']==d}
            qrels={r['qid']:{} for r in rows}
            if name=='native':
                for line in (root/'data/track1_tempo'/d/'qrels_train.txt').read_text(encoding='utf8').splitlines():
                    q,_,doc,rel=line.split()
                    if q in qrels:qrels[q][doc]=int(rel)
            else:
                with zipfile.ZipFile(root/'experiments/second-retriever-scifact-20261203/scifact.zip') as z:
                    table=csv.DictReader(io.StringIO(z.read('scifact/qrels/test.tsv').decode()),delimiter='\t')
                    for r in table:qrels[r['query-id']][r['corpus-id']]=int(r['score'])
                assert not set(qrels)&{doc for r in rows for doc in r['mixed']}
            evaluator=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut.10'})
            domain_report[d]={}
            for arm in rows[0]['ranks']:
                run={r['qid']:{doc:float(100-i) for i,doc in enumerate(r['ranks'][arm])} for r in rows}
                official=evaluator.evaluate(run)
                assert len(official)==len(reference)==len(rows)
                scores=[v['ndcg_cut_10'] for v in official.values()]
                worst=max(abs(v['ndcg_cut_10']-reference[q][arm]) for q,v in official.items())
                maximum=max(maximum,worst)
                assert worst<1e-12
                domain_report[d][arm]=float(np.mean(scores))
        macro={arm:float(np.mean([v[arm] for v in domain_report.values()])) for arm in next(iter(domain_report.values()))}
        assert all(abs(v-records['macro'][k])<1e-12 for k,v in macro.items())
        report[name]=dict(queries=len(packet['rows']),domains=len(domain_report),max_query_error=maximum,per_domain=domain_report,macro=macro)
    path=PUBLIC/'fixed_pool_cutoff_metric_replay_20261203.json'
    path.write_text(json.dumps(dict(datasets=report,metric='pytrec_eval ndcg_cut.10',result_file_sha256=file_sha(PUBLIC/'fixed_pool_cutoff_results_20261203.json.gz')),indent=2)+'\n',encoding='utf8')
    print({k:(v['queries'],v['max_query_error']) for k,v in report.items()})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(cli.parse_args().root)
