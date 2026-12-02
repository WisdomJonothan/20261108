"""Trace which native train queries/positive IDs entered canonical CE group construction."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from conditional_residual_retrieval import DOMAINS, file_sha, load
from score_query_fusion_ce import digest


def summarize(rows):
    return dict(queries=len(rows),partition=dict(Counter(r['partition'] for r in rows)),
        any_gold_in_fit_positive_inventory=sum(r['positive_overlap']>0 for r in rows),
        any_gold_in_fit_negative_inventory=sum(r['negative_overlap']>0 for r in rows),
        neither_fit_nor_early_stop=sum(r['partition'] not in ('fit_group','early_stop_evaluated') for r in rows),
        neither_fit_nor_early_stop_and_no_positive_id_in_fit_groups=sum(
            r['partition'] not in ('fit_group','early_stop_evaluated') and r['positive_overlap']==r['negative_overlap']==0
            for r in rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument('--output',type=Path,required=True)
    a = cli.parse_args()
    res = a.repo/'results'
    split = json.loads((res/'val_qids_e2.json').read_text())
    log = [json.loads(x) for x in (res/'ce_ft/train_log_v2m3_pool8_e2.jsonl').read_text().splitlines()]
    event = next(e for e in log if e.get('event')=='data_loaded')
    records, identities, per_domain = [], {}, {}
    for domain in DOMAINS:
        qpath = a.root/'data/track1_tempo'/domain/'qrels_train.txt'
        gold = defaultdict(set)
        for line in qpath.read_text(encoding='utf8').splitlines():
            q,_,d,label = line.split()
            if int(label)>0:
                gold[q].add(d)
        gpath = res/f'ce_train_groups_{domain}.jsonl'
        groups = [json.loads(line) for line in gpath.read_text(encoding='utf8').splitlines()]
        group_ids = {g['qid'] for g in groups}
        excluded, evaluated = set(split['exclude'][domain]), set(split['eval'][domain])
        assert evaluated<=excluded<=group_ids<=gold.keys() and len(group_ids)==len(groups)
        assert len(evaluated)==event['val_queries'][domain]
        fitted = group_ids-excluded
        positives, negatives = set(), set()
        for g in groups:
            if g['qid'] in fitted:
                for doc in g['docs']:
                    (positives if doc['label']>0 else negatives).add(doc['id'])
        selected = []
        for q,docs in gold.items():
            category = ('fit_group' if q in fitted else 'early_stop_evaluated' if q in evaluated else
                        'held_out_group_unevaluated' if q in excluded else 'no_training_group')
            selected.append(dict(domain=domain,qid=q,partition=category,positive_overlap=len(docs&positives),
                                 negative_overlap=len(docs&negatives)))
        records.extend(selected)
        per_domain[domain] = summarize(selected)
        identities[domain] = dict(qrels_file_sha256=file_sha(qpath),group_rows_sha256=digest(groups))
    lookup = {(r['domain'],r['qid']):r for r in records}
    inventory = summarize(records)
    assert len(records)==len(lookup)==1211 and inventory['partition']['fit_group']==event['train_groups']==942
    historical = load(a.root/'experiments/strong-dense-backbone-20261202/queries.private.json.gz')
    assert historical['sha256']==digest(historical['rows'])
    panels = {}
    for cohort in sorted({r['cohort'] for r in historical['rows']}):
        selected = [lookup[r['domain'],r['qid']] for r in historical['rows'] if r['cohort']==cohort]
        panels[cohort] = summarize(selected)
        panels[cohort]['per_domain'] = {d:summarize([r for r in selected if r['domain']==d])
            for d in sorted({r['domain'] for r in selected})}
    result = dict(all_train=inventory,per_domain=per_domain,historical_panels=panels,
        source_identities=identities,split_sha256=digest(split),panel_sha256=historical['sha256'],
        training_log_record=event,partition_definition='Actual canonical checkpoint group split and early-stopping inventory',
        scope='Native TRAIN only. Membership in a fit group is exposure eligibility, independent of which sampled windows entered an optimizer step. Document identity is domain and released document ID. No rankings or dev/test judgments accessed.')
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('All train', inventory)
    for k,v in panels.items():
        print(k,{key:value for key,value in v.items() if key!='per_domain'})


if __name__=='__main__':
    main()
