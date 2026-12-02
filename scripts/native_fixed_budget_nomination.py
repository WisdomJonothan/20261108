"""Frozen two-source proposal test on the registered native TRAIN screening panels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import load, save
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_support_anchors import bootstrap

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO / 'results/analysis'
FROZEN = PUBLIC / 'native_fixed_budget_nomination_ranks_20261203.json.gz'
RESULT = PUBLIC / 'native_fixed_budget_nomination_results_20261203.json.gz'


def z(values):
    deviation = values.std()
    return (values - values.mean()) / deviation if deviation > 1e-12 else np.zeros_like(values)


def predict(root):
    start = perf_counter()
    rows, sources = [], {}
    for archived in sorted(PUBLIC.glob('strong_dense_backbone_*_rankings_20261202.json.gz')):
        domain = archived.name.split('_')[3]
        path = root / 'experiments/strong-dense-backbone-20261202' / domain
        locked = load(archived)
        retrieval = load(path / 'retrieval.json.gz')
        old = load(path / 'old-space-scores.json.gz')
        bank = load(path / 'ce.private.json.gz')
        for packet, key in [(locked, 'sha256'), (retrieval, 'sha256'), (old, 'sha256'), (bank, 'row_sha256')]:
            assert digest(packet['rows']) == packet[key]
        assert [retrieval['sha256'],old['sha256'],bank['row_sha256']] == [
            locked['retrieval_sha256'],locked['old_space_sha256'],locked['ce_sha256']]
        sources[domain] = locked['sha256']
        for prior, source, legacy, scored in zip(locked['rows'],retrieval['rows'],old['rows'],bank['rows'],strict=True):
            docs = source['docs']
            assert docs == scored['docs'] == legacy['docs']
            assert len({r['qid'] for r in (prior,source,legacy,scored)}) == 1
            first, second = (prior['ranks'][key] for key in ('old_original/dense','2048/dense'))
            mixed = list(dict.fromkeys(doc for pair in zip(first,second,strict=True) for doc in pair))[:100]
            index = {doc:i for i, doc in enumerate(docs)}
            rankmaps = [{doc:rank for rank,doc in enumerate(pool,1)} for pool in (first,second)]
            values = {'old': np.asarray(legacy['dense']), 'new': np.asarray(source['dense']['2048']),
                      'rrf': np.array([sum(1/(60+r[doc]) for r in rankmaps if doc in r) for doc in docs])}
            ce = np.asarray([x['score'] for x in scored['documents']])
            def rerank(pool, key):
                ix = [index[d] for d in pool]
                order = np.argsort(-(z(values[key][ix]) + z(ce[ix])),kind='stable')
                return [pool[i] for i in order]
            assert rerank(source['pools']['old_original'],'old') == prior['ranks']['old_original/fusion']
            assert rerank(source['pools']['2048'],'new') == prior['ranks']['2048/fusion']
            ranks = {key:rerank(mixed,key) for key in values}
            ranks.update(base=prior['ranks']['old_original/fusion'], replacement=prior['ranks']['2048/fusion'])
            costs = {arm:{key:sum(scored['documents'][index[d]][key] for d in pool)
                          for key in ('model_inputs','input_tokens')} for arm,pool in [('mixed',mixed),('base',first)]}
            assert all(len(set(pool)) == len(pool) == 100 for pool in ranks.values())
            rows.append(dict(domain=domain,qid=source['qid'],cohort=source['cohort'],ranks=ranks,costs=costs))
    assert len(sources) == 13 and Counter(r['cohort'] for r in rows) == {'242':242,'191':191}
    save(FROZEN,dict(rows=rows,sha256=digest(rows),parent_rank_sha256=sources,seconds=perf_counter()-start,
                     new_model_calls=0,scope='Reused native TRAIN screening panels, cache replay'))


def grade(root):
    from check_head_release import label_bank
    packet = load(FROZEN)
    rows = packet['rows']
    assert len(rows) == 433 and digest(rows) == packet['sha256']
    labels = label_bank(rows,root/'data/track1_tempo',None,'reteco')
    per_query, reports = [], defaultdict(lambda:defaultdict(list))
    for row in rows:
        d,q,panel = row['domain'],row['qid'],row['cohort']
        gold, ranks = labels[d,q],row['ranks']
        assert gold
        base, mixed = ranks['base'],ranks['old']
        keep = set(base[:10]) & set(mixed[:10])
        vals = {k:ndcg_at_k(rr,gold) for k,rr in ranks.items()}
        vals.update(primary_delta=vals['old']-vals['base'],vs_rrf=vals['old']-vals['rrf'],
                    candidates_new=len(set(mixed)-set(base)),gained_positive=len((set(mixed)-set(base)) & gold),
                    lost_positive=len((set(base)-set(mixed)) & gold))
        for group,pool in [('base',base),('mixed',mixed)]:
            hits=set(pool)&gold
            vals[group+'_recall'] = len(hits)/len(gold)
            vals[group+'_oracle'] = ndcg_at_k(sorted(hits),gold)
        # Keep the original ideal denominator when splitting the relevance gains.
        scale = sum(1/np.log2(i+2) for i in range(min(10,len(gold))))
        def contribution(pool, subset):
            return sum(1/np.log2(i+2) for i,doc in enumerate(pool[:10]) if doc in gold and doc in subset)/scale
        vals.update(admissions=contribution(mixed,set(mixed[:10])-keep),
                    exits=-contribution(base,set(base[:10])-keep),
                    retained=contribution(mixed,keep)-contribution(base,keep))
        assert abs(sum(vals[k] for k in ('admissions','exits','retained'))-vals['primary_delta'])<1e-12
        for k,v in vals.items():
            reports[panel][k].append((d,q,v))
        per_query.append(dict(domain=d,qid=q,cohort=panel,metrics=vals))
    summary={p:{k:bootstrap(records) for k,records in metrics.items()} for p,metrics in reports.items()}
    effect=[summary[p]['primary_delta'] for p in ('242','191')]
    advance=(all(e['point']>0 and e['leave_one_domain_range'][0]>0 for e in effect)
             and any(e['point']>=.01 for e in effect) and any(e['ci95'][0]>0 for e in effect))
    save(RESULT,dict(rows=per_query,panels=summary,advance=advance,rank_sha256=packet['sha256']))
    print({p:(s['primary_delta']['point'],s['primary_delta']['ci95']) for p,s in summary.items()},advance)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    args=cli.parse_args()
    (predict if args.stage=='freeze' else grade)(args.root)
