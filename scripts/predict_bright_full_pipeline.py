"""Freeze the four matched core-pipeline cells; never open BRIGHT gold fields."""
import argparse
import json
from pathlib import Path
import numpy as np

from conditional_residual_retrieval import load,save
from score_query_fusion_ce import digest
from prepare_bright_full_pipeline import DOMAINS


def predict(work,domain,output):
    folder=work/domain
    retrieval=load(folder/'retrieval.json.gz')
    assert digest(retrieval['rows'])==retrieval['sha256']
    lock=json.loads((Path(__file__).resolve().parents[1]/'results/analysis/bright_full_pipeline_query_lock_20261202.json').read_text(encoding='utf8'))
    scores={arm:load(folder/f'ce-{arm}.private.json.gz') for arm in ('zero','tuned')}
    for arm,bank in scores.items():
        assert digest(bank['rows'])==bank['row_sha256']
        assert bank['model_sha256']==lock['zero_ce_sha256' if arm=='zero' else 'canonical_ce_sha256']
        assert len(bank['rows'])==len(retrieval['rows'])
    assert scores['zero']['query_sha256']==scores['tuned']['query_sha256']
    assert scores['zero']['recipe']==scores['tuned']['recipe']
    rows=[]
    logical={}
    for r,a,b in zip(retrieval['rows'],scores['zero']['rows'],scores['tuned']['rows'],strict=True):
        assert r['qid']==a['qid']==b['qid'] and r['docs']==a['docs']==b['docs']
        for left,right in zip(a['documents'],b['documents'],strict=True):
            assert left['window_input_lengths']==right['window_input_lengths'], 'Model controls see different token lengths'
        docs=r['docs']
        index={d:i for i,d in enumerate(docs)}
        def z(x):
            return (x-x.mean())/x.std() if x.std()>1e-12 else x*0
        def ranked(pool,values):
            return [docs[i] for i in pool[np.argsort(-values,kind='stable')]]
        ranks={}
        per_query={}
        for encoder in ('frozen','adapted'):
            selected=np.array([index[d] for d in r['pools'][encoder]])
            dense=np.array(r['dense'][encoder])[selected]
            ranks[encoder+'/dense']=ranked(selected,dense)
            for arm,bank in [('zero',a),('tuned',b)]:
                values=np.array([d['score'] for d in bank['documents']])[selected]
                ranks[encoder+'/'+arm+'_ce']=ranked(selected,values)
                ranks[encoder+'/'+arm+'_fusion']=ranked(selected,z(dense)+z(values))
                cell=encoder+'/'+arm
                per_query[cell]={k:sum(bank['documents'][i][k] for i in selected) for k in ('model_inputs','input_tokens')}
                logical.setdefault(cell,dict(model_inputs=0,input_tokens=0))
                for key,value in per_query[cell].items():
                    logical[cell][key]+=value
        rows.append(dict(domain=domain,qid=r['qid'],cohort='BRIGHT',ranks=ranks,
                         native_exact_overlap=r['native_exact_overlap'],logical_cost=per_query))
    save(output,dict(rows=rows,sha256=digest(rows),retrieval_sha256=retrieval['sha256'],
                     score_sha256={arm:s['row_sha256'] for arm,s in scores.items()},
                     model_sha256={arm:s['model_sha256'] for arm,s in scores.items()},logical_cost=logical,
                     shared_cost={arm:s['new_cost'] for arm,s in scores.items()},
                     no_gold_read=True,scope='Fixed full-corpus core-pipeline transfer; independent of official RETECO dev'))
    print('Full BRIGHT complete rankings frozen',domain,len(rows),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--domain',choices=DOMAINS,required=True)
    cli.add_argument('--output',type=Path,required=True)
    a=cli.parse_args()
    predict(a.work,a.domain,a.output)
