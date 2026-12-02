"""Grade the complete native three-fold study after validating all 1,211 predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import attribute, paired_intervals
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from evaluate_bright_full_pipeline import ndcg
from lib_reteco import load_qrels
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    cli.add_argument('--output',type=Path,required=True)
    a = cli.parse_args()
    plan = json.loads((a.public/'native_crossfit_assignment_20261203.json').read_text())
    assert plan['sha256']==digest(plan['rows'])
    locked = {}
    for fold in range(3):
        path = a.public/f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
        if not path.exists():
            raise SystemExit(f'Waiting for complete native cross-fit rankings in fold {fold}; no qrels opened')
        packet = load(path)
        expected = {(r['domain'],r['qid']) for r in plan['rows'] if r['fold']==fold}
        assert packet['assignment_sha256']==plan['sha256'] and packet['sha256']==digest(packet['rows'])
        assert {(r['domain'],r['qid']) for r in packet['rows']}==expected and len(packet['rows'])==len(expected)
        assert all(r['fold']==fold and all(set(s)==set(r['dense']) and len(s)==len(set(s))==100
                   for s in r['ranks'].values()) for r in packet['rows'])
        locked[fold]=(packet,file_sha(path))
    assert sum(len(p['rows']) for p,_ in locked.values())==1211
    work = a.root/'experiments/native-crossfit-20261203'
    sources = {}
    for d in DOMAINS:
        folder = a.root/'data/track1_tempo'/d
        assert file_sha(folder/'qrels_train.txt')==plan['sources'][d]['qrels_train.txt']
        sources[d]=load_qrels(folder,'train')
    groups = {(r['domain'],r['qid']):r['component'] for r in plan['rows']}
    rows, costs = [], {}
    names = ('delta','dense_top10','dense_11_to_100','outside_minus_inside','all_gold10_delta')
    for fold,(packet,fingerprint) in locked.items():
        costs[fold]=dict(rank_file_sha256=fingerprint,inference_cost=packet['inference_cost'],process_clocks=packet['clocks'])
        logs = [json.loads(line) for line in (a.public/f'native_crossfit_fold{fold}_training_20261203.jsonl').read_text().splitlines()]
        assert logs[-1]['full_state_sha256']==packet['snapshot']['full_state_sha256']
        costs[fold]['training']=logs[-1]
        negative = {}
        for d in DOMAINS:
            fit_path = work/f'fold{fold}/results'/f'ce_train_groups_{d}.jsonl'
            fit = [json.loads(line) for line in fit_path.read_text(encoding='utf8').splitlines()]
            negative[d]={doc['id'] for g in fit for doc in g['docs'] if doc['label']==0}
        for r in packet['rows']:
            d,q = r['domain'],r['qid']
            gold = {doc for doc,y in sources[d][q].items() if y>0}
            zs,ts = r['ranks']['zero/fusion'],r['ranks']['tuned/fusion']
            hit = attribute(r['dense'],zs,ts,gold)
            inside,outside = np.array(hit['change']).sum(axis=1)
            all_before,all_after = int(gold<=set(zs[:10])),int(gold<=set(ts[:10]))
            scores = {k:ndcg(seq,gold) for k,seq in r['ranks'].items()}
            scores['dense']=ndcg(r['dense'],gold)
            rows.append(dict(fold=fold,domain=d,qid=q,component=groups[d,q],scores=scores,
                gold_as_fit_negative=bool(gold&negative[d]),no_positive_pool=not hit['pool_has_positive'],
                all_gold_zero=all_before,all_gold_tuned=all_after,recall100=len(gold&set(r['dense']))/len(gold),
                values=[hit['delta'],inside,outside,outside-inside,all_after-all_before]))
    by_domain = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    values = np.array([r['values'] for r in rows])
    inference = paired_intervals(rows,by_domain,values,DOMAINS,names,[r['component'] for r in rows])
    def group_summary(chosen):
        return dict(queries=len(chosen),mean_scores={k:float(np.mean([r['scores'][k] for r in chosen])) for k in rows[0]['scores']},
            no_positive_pools=sum(r['no_positive_pool'] for r in chosen),
            recall100=float(np.mean([r['recall100'] for r in chosen])),
            gold_as_fit_negative=sum(r['gold_as_fit_negative'] for r in chosen),
            all_gold10={arm:float(np.mean([r['all_gold_'+arm] for r in chosen])) for arm in ('zero','tuned')},
            effects=dict(zip(names,np.mean([r['values'] for r in chosen],axis=0).tolist(),strict=True)))
    per_domain = {d:group_summary([rows[i] for i in selected]) for d,selected in zip(DOMAINS,by_domain,strict=True)}
    exposure = {}
    for seen in (False,True):
        subset = [r for r in rows if r['gold_as_fit_negative']==seen]
        groups_with_rows = {d:group_summary([r for r in subset if r['domain']==d]) for d in sorted({r['domain'] for r in subset})}
        exposure['in_fit_negative_inventory' if seen else 'absent_from_fit_negative_inventory'] = dict(
            questions=len(subset),per_domain=groups_with_rows,
            domain_macro_delta_over_observed_domains=float(np.mean([v['effects']['delta'] for v in groups_with_rows.values()])) if groups_with_rows else None)
    macro = {k:float(np.mean([v['mean_scores'][k] for v in per_domain.values()])) for k in rows[0]['scores']}
    assert abs(macro['tuned/fusion']-macro['zero/fusion']-inference['estimates']['delta']['point'])<1e-12
    historical = load(a.root/'experiments/strong-dense-backbone-20261202/queries.private.json.gz')
    assert historical['sha256']==digest(historical['rows'])
    cohorts = {}
    for cohort in sorted({r['cohort'] for r in historical['rows']}):
        keys = {(r['domain'],r['qid']) for r in historical['rows'] if r['cohort']==cohort}
        subset = [r for r in rows if (r['domain'],r['qid']) in keys]
        per = {d:group_summary([r for r in subset if r['domain']==d]) for d in sorted({r['domain'] for r in subset})}
        cohorts[cohort] = dict(queries=len(subset),per_domain=per,
            macro_delta=float(np.mean([v['effects']['delta'] for v in per.values()])))
    result = dict(scope='All official TRAIN queries, out-of-fold; official dev/test excluded',queries=len(rows),
        assignment_sha256=plan['sha256'],per_domain=per_domain,domain_macro=macro,paired_inference=inference,
        no_positive_pools=sum(r['no_positive_pool'] for r in rows),historical_cohorts=cohorts,fold_costs=costs,
        per_query=rows,source_cluster='Components share released positive ID, normalized positive text or normalized query text',
        fit_negative_inventory_sensitivity=exposure,
        all_gold10_macro={arm:float(np.mean([v['all_gold10'][arm] for v in per_domain.values()])) for arm in ('zero','tuned')})
    save(a.output,result)
    print('Native 1,211-question out-of-fold macro scores',macro)


if __name__=='__main__':
    main()
