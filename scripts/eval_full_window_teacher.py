"""Freeze teacher ranks separately from scoring native training-panel labels."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from conditional_residual_retrieval import load, save
from score_query_fusion_ce import digest


def predict(work, output):
    source = load(work/'inputs.private.json.gz')
    teacher = load(work/'server-scores.json.gz')
    assert not teacher['smoke'] and digest(source['rows']) == source['sha256'] == teacher['input_sha256']
    assert digest(teacher['rows']) == teacher['rows_sha256']
    assert len(source['rows']) == len(teacher['rows'])
    bge = load(Path('D:/RETECO/experiments/adapted-probe-bge-20261202/ce.private.json.gz'))
    bank = {(r['domain'], r['qid']): dict(zip(r['docs'], r['documents'], strict=True)) for r in bge['rows']}
    rows = []
    for r, t in zip(source['rows'], teacher['rows'], strict=True):
        assert (r['domain'], r['qid']) == (t['domain'], t['qid'])
        docs = [d['id'] for d in r['documents']]
        assert docs == [d['id'] for d in t['documents']] and len(docs) == 100
        def z(x):
            return (x-x.mean())/x.std() if x.std() > 1e-12 else x*0
        dense = np.array(r['dense'])
        values = {'bge': np.array([bank[r['domain'],r['qid']][d]['score'] for d in docs])}
        for arm in ('title', 'full'):
            values[arm] = np.array([d['scores'][arm]['max_logit'] for d in t['documents']])
            values[arm+'_prob'] = 1/(1+np.exp(-np.clip(values[arm], -700, 700)))
        ranks = {}
        for arm, score in values.items():
            for kind, combined in [('ce', score), ('local', z(dense)+z(score))]:
                ranks[arm+'/'+kind] = [docs[i] for i in np.argsort(-combined, kind='stable')]
        rows.append(dict(domain=r['domain'], qid=r['qid'], cohort=r['cohort'], ranks=ranks))
    save(output, dict(rows=rows, sha256=digest(rows), input_sha256=source['sha256'],
                      score_sha256=teacher['rows_sha256'], model_hashes=teacher['model_hashes']))
    print('Complete pilot ranks frozen', len(rows))


def grade(path, output):
    from check_head_release import label_bank
    from test_support_anchors import bootstrap
    from ir_metrics import ndcg_at_k
    packet = load(path)
    assert digest(packet['rows']) == packet['sha256']
    gold = label_bank(packet['rows'], Path('D:/RETECO/data/track1_tempo'),
                      Path('D:/RETECO/data/external_evidence_20261129'), 'reteco')
    groups = defaultdict(lambda: defaultdict(list))
    for r in packet['rows']:
        values = {k: ndcg_at_k(seq, gold[r['domain'], r['qid']], 10) for k, seq in r['ranks'].items()}
        values['full_minus_bge'] = values['full/ce']-values['bge/ce']
        values['full_minus_title'] = values['full/ce']-values['title/ce']
        for key, value in values.items():
            groups[r['cohort']][key].append((r['domain'], r['qid'], value))
            if r['domain'] != 'iota':
                groups[r['cohort']+'_no_iota'][key].append((r['domain'], r['qid'], value))
    def summarize(records):
        summary = bootstrap(records)
        # One question/domain cannot estimate within-domain query uncertainty.
        assert len(records) == len(summary['per_domain'])
        summary['ci95'] = None
        summary['within_domain_interval_reason'] = 'One query per domain; no within-domain replication'
        values = np.array(list(summary['per_domain'].values()))
        rng = np.random.default_rng(431)
        draws = rng.integers(len(values), size=(5000, len(values)))
        summary['domain_resampling_ci95_sensitivity'] = np.quantile(values[draws].mean(1), [.025,.975]).tolist()
        return summary
    panels = {c: {k: summarize(v) for k, v in group.items()} for c, group in groups.items()}
    eligible = all(panels[c]['full_minus_bge']['point'] >= .02 and
                   panels[c]['full_minus_title']['point'] > 0 for c in ('242', '191'))
    save(output, dict(panels=panels, screening_gate=eligible, prediction_sha256=packet['sha256'],
                      scope='Repeated native training-panel capacity pilot, not fresh transfer or official dev'))
    print('Teacher capacity screening gate', eligible)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('predict', 'grade'))
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/full-window-teacher-20261202'))
    cli.add_argument('--predictions', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    a = cli.parse_args()
    if a.stage == 'predict':
        predict(a.work, a.predictions)
    else:
        grade(a.predictions, a.output)
