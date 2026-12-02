"""Freeze whole-backbone ranks and predeclared reference controls, without gold."""
import argparse
from pathlib import Path
import numpy as np
from conditional_residual_retrieval import load, save
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/strong-dense-backbone-20261202'))
    cli.add_argument('--baseline', type=Path, default=Path('D:/RETECO/experiments/adapted-probe-bge-20261202/retrieval.json.gz'))
    cli.add_argument('--domain', required=True)
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    source = load(a.baseline)
    old = {(r['domain'], r['qid']): r for r in source['rows']}
    folder = a.work / a.domain
    retrieval = load(folder / 'retrieval.json.gz')
    bank = load(folder / 'ce.private.json.gz')
    cross = load(folder / 'old-space-scores.json.gz')
    assert digest(cross['rows']) == cross['sha256'] and cross['retrieval_sha256'] == retrieval['sha256']
    assert digest(source['rows']) == source['sha256'] == retrieval['baseline_sha256']
    assert digest(retrieval['rows']) == retrieval['sha256']
    assert digest(bank['rows']) == bank['row_sha256']
    assert bank['query_sha256'] == retrieval['query_sha256']
    assert bank['model_sha256'] == '0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682'
    assert bank['recipe'] == dict(q_mode='title', q_cap_words=256, q_tokens=256, window=250,
                                  stride=192, max_length=510, pool='max', batch=32, retain_window_scores=True)
    rows = []
    def z(values, reference):
        std = reference.std()
        return (values-reference.mean())/std if std > 1e-12 else values*0
    for r, score, oldscore in zip(retrieval['rows'], bank['rows'], cross['rows'], strict=True):
        assert (r['domain'], r['qid'], r['docs']) == (score['domain'], score['qid'], score['docs'])
        assert (r['domain'], r['qid'], r['docs']) == (oldscore['domain'], oldscore['qid'], oldscore['docs'])
        docs = r['docs']
        index = {d: i for i, d in enumerate(docs)}
        ce = np.array([v['score'] for v in score['documents']])
        old_dense = np.array(oldscore['dense'])
        positions = {arm: np.array([index[d] for d in pool]) for arm, pool in r['pools'].items()}
        ranks, costs = {}, {}
        def ranked(selected, values):
            return [docs[i] for i in selected[np.argsort(-values, kind='stable')]]
        original = positions['old_original']
        for cap in ('2048', '512'):
            dense = np.array(r['dense'][cap])
            selected = positions[cap]
            ranks[cap+'/dense'] = ranked(selected, dense[selected])
            ranks[cap+'/ce'] = ranked(selected, ce[selected])
            ranks[cap+'/fusion'] = ranked(selected, z(dense[selected], dense[selected])+z(ce[selected], ce[selected]))
            ranks[cap+'/old_pool_fusion'] = ranked(original, z(dense[original], dense[original])+z(ce[original], ce[original]))
            ranks[cap+'/original_reference_fusion'] = ranked(selected, z(dense[selected], dense[original])+z(ce[selected], ce[original]))
            ranks[cap+'/old_pool_new_reference_fusion'] = ranked(original, z(dense[original], dense[selected])+z(ce[original], ce[selected]))
            ranks[cap+'/old_score_fusion'] = ranked(selected, z(old_dense[selected], old_dense[selected])+z(ce[selected], ce[selected]))
            ranks[cap+'/old_score_original_reference_fusion'] = ranked(selected, z(old_dense[selected], old_dense[original])+z(ce[selected], ce[original]))
            costs[cap] = {key: sum(score['documents'][i][key] for i in selected) for key in ('model_inputs', 'input_tokens')}
        previous = old[r['domain'], r['qid']]
        lookup = {d: v for d, v in zip(previous['docs'], previous['dense'], strict=True)}
        dense = np.array([lookup[docs[i]] for i in original])
        ranks['old_original/dense'] = ranked(original, dense)
        ranks['old_original/ce'] = ranked(original, ce[original])
        ranks['old_original/fusion'] = ranked(original, z(dense, dense)+z(ce[original], ce[original]))
        rows.append(dict(domain=r['domain'], qid=r['qid'], cohort=r['cohort'], ranks=ranks, logical_ce_cost=costs))
    save(a.output, dict(rows=rows, sha256=digest(rows), retrieval_sha256=retrieval['sha256'],
        ce_sha256=bank['row_sha256'], old_space_sha256=cross['sha256'], model_sha256=bank['model_sha256'],
        primary='2048/fusion', shared_new_cost=bank['new_cost'], inherited_cache=bank['inherited_cache'],
        no_gold_read=True, scope='Fixed native TRAIN screening; candidate-budget-matched whole-backbone replacement'))
    print('Native full-backbone rankings frozen', a.domain, len(rows), flush=True)


if __name__ == '__main__':
    main()
