"""Replay prespecified candidate policies and account for discounted evidence."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np

from check_head_release import label_bank
from fuse_scores import norm
from ir_metrics import ndcg_at_k
from query_seed_statistics import joint_effect


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def alternating(a, b):
    return list(dict.fromkeys(d for pair in zip(a, b) for d in pair))[:100]


def reciprocal(a, b):
    votes = Counter()
    for ranking in (a, b):
        for i, doc in enumerate(ranking, 1):
            votes[doc] += 1 / (60 + i)
    return sorted(votes, key=lambda d: (-votes[d], d))[:100]


def account(old, new, gold):
    """Full gold IDCG, including documents outside both candidate pools."""
    added = (set(new) - set(old)) & gold
    lost = (set(old) - set(new)) & gold
    shared = set(new) & set(old) & gold
    idcg = sum(1/log2(i+2) for i in range(min(10, len(gold))))

    def contribution(order, docs):
        return sum(1/log2(i+2) for i, d in enumerate(order[:10]) if d in docs)/idcg

    effects = dict(added_dcg=contribution(new, added), lost_dcg=-contribution(old, lost),
                   shared_dcg=contribution(new, shared)-contribution(old, shared))
    delta = ndcg_at_k(new, gold, 10)-ndcg_at_k(old, gold, 10)
    assert abs(sum(effects.values())-delta) < 1e-10
    counts = dict(added100=len(added), added10=len(added & set(new[:10])),
                  lost100=len(lost), lost10=len(lost & set(old[:10])))
    return effects | {'data_delta': delta}, counts


def score_external(row, book, reference, arm, gold):
    a, b = (row['candidate_sets'][key] for key in ('frozen', arm))
    dense = {key: dict(zip(row['docs'], row['dense_scores'][key])) for key in ('frozen', arm)}
    def rank(pool, blend=False, calibration=None):
        def standard(values, ref):
            values = np.asarray(values, dtype=float)
            ref = np.asarray(ref, dtype=float)
            return (values-ref.mean())/ref.std() if ref.std() else values*0
        def scores(mapping):
            return standard([mapping[d] for d in pool], [mapping[d] for d in (calibration or pool)])
        adapted = scores(dense[arm])
        if blend:
            adapted = (adapted + scores(dense['frozen']))/2
        total = adapted + scores({d: v['score'] for d, v in book.items()})
        return [pool[i] for i in sorted(range(len(pool)), key=lambda i: -total[i])]

    mixed = alternating(a, b)
    assert len(mixed) == len(set(mixed)) == 100
    joint, fixed = rank(b), rank(a)
    assert joint == reference[arm+'__joint'] and fixed == reference[arm+'__score_only']
    bridge = rank(b, calibration=a)
    rankings = {'joint': joint, 'fixed': fixed, 'frozen': reference['frozen'], 'alternate': rank(mixed),
                'rrf_pool': rank(reciprocal(a,b)), 'alternate_blend': rank(mixed, blend=True)}
    values = {k: ndcg_at_k(v,gold,10) for k,v in rankings.items()}
    bridge_value = ndcg_at_k(bridge,gold,10)
    values.update(membership=bridge_value-values['fixed'], recalibration=values['joint']-bridge_value)
    for control in ('fixed','joint','frozen','rrf_pool','alternate_blend'):
        values['alternate_minus_'+control] = values['alternate']-values[control]
    for name, pool in [('alternate',mixed),('joint',b),('fixed',a),('rrf_pool',rankings['rrf_pool'])]:
        lengths = [n for d in pool for n in book[d]['window_input_lengths']]
        values[name+'_windows'] = len(lengths)
        values[name+'_tokens'] = sum(lengths)
    return values


def evaluate(rows, refs, get_values, native):
    totals = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        domain, qid = row['domain'], row['qid']
        gold = refs[domain,qid]
        assert gold
        source = qid.rsplit('_',1)[0] if native else qid
        for budget in (8,24):
            per_seed = defaultdict(list)
            for seed in (431,432,433):
                keys = [f'{size}_e{budget}_s{seed}' for size in ('small','large')]
                old, new, extra = get_values(row,keys,gold)
                effects, counts = account(old, new, gold)
                totals[str(budget)].update(counts)
                for k,v in (effects | extra).items():
                    per_seed[k].append(v)
            for k,v in per_seed.items():
                groups[f'{budget}/{k}'][domain][source].append(v)
    stats = {key:joint_effect(values) for key,values in groups.items()}
    return dict(questions=len(rows), counts=totals, estimates=stats)


def external(directory, data):
    packets = read(directory/'fusion-inputs.private.json.gz')
    cache = read(directory/'fusion-ce.json.gz')
    ranks = read(directory/'fusion-ranks.json.gz')
    assert packets['query_sha256']==cache['query_sha256']==ranks['query_sha256']
    assert cache['row_sha256']==ranks['ce_row_sha256']
    rows = packets['rows']
    def by_key(records):
        return {(r['dataset'],r['domain'],r['qid']): r for r in records}
    lookup, scores = by_key(ranks['rows']), by_key(cache['rows'])
    def values(row, keys, gold):
        key = (row['dataset'],row['domain'],row['qid'])
        reference = lookup[key]['rankings']
        scored = scores[key]
        book = dict(zip(scored['docs'],scored['documents']))
        old,new = (reference[k+'__joint'] for k in keys)
        return old,new,score_external(row, book, reference, keys[1], gold)
    return {dataset: evaluate(subset,label_bank(subset,None,data,dataset),values,False)
            for dataset in ('musique','multihop_news') if (subset:=[r for r in rows if r['dataset']==dataset])}


def native(directory, data):
    bank = read(directory/'retrieval-ranks.json.gz')
    rows = [r for r in bank['rows'] if r['dataset']=='reteco']
    refs = label_bank(rows,data,None,'reteco')
    def values(row, keys, gold):
        old,new = (row['rankings'][k][:100] for k in keys)
        frozen = row['rankings']['frozen'][:100]
        mixed = alternating(frozen,new)
        extra = {}
        for k,v in [('frozen',frozen),('joint',new),('alternate',mixed)]:
            extra[k+'_recall'] = len(set(v)&gold)/len(gold)
            ideal = sorted(v, key=lambda d: d not in gold)
            extra[k+'_oracle'] = ndcg_at_k(ideal,gold,10)
        for metric in ('recall','oracle'):
            for base in ('frozen','joint'):
                extra[f'alternate_minus_{base}_{metric}'] = extra['alternate_'+metric]-extra[base+'_'+metric]
        return old,new,extra
    return {str(n):evaluate([r for r in rows if r['size']==n],refs,values,True) for n in (450,242,191)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--task',choices=['native','external'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    study=args.root/'experiments/query-data-coverage-20261130'
    start=perf_counter()
    if args.task=='native':
        panels=native(study,args.root/'data/track1_tempo')
    else:
        panels={label:external(path,args.root/'data/external_evidence_20261129')
                for label,path in [('previous96_32',study),('previous48_32',study/'confirmation')]}
    obj=dict(panels=panels,replay_seconds=perf_counter()-start,new_model_calls=0,role='retrospective paired replay')
    args.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
