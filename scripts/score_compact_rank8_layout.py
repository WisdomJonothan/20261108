"""Freeze compact layout policies and score each retrieval collection independently."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import roc_auc_score

from analyze_bright_boundary_transfer import paired_intervals
from audit_head_evidence_gate import approves
from audit_retained_evidence_pair import decide, key
from conditional_residual_retrieval import file_sha, load as load_gzip, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from run_compact_rank8_layout import PANELS
from score_anchor_inference import load
from score_rank8_factorial_layout import LAYOUTS, effects, mechanism, offer_margin


PARTIAL = ('boundary_and_disagreement', 'boundary_only', 'disagreement_only', 'hash_control')
POLICIES = ('current', 'strict_diagonal', *LAYOUTS, *PARTIAL)
CONTRASTS = (('diagonal', 'strict_diagonal'), ('fixed_letter_a', 'diagonal'),
             ('fixed_second_position', 'diagonal'), ('full', 'diagonal'),
             *((arm, 'diagonal') for arm in PARTIAL),
             (PARTIAL[0], 'hash_control'), (PARTIAL[0], 'full'))


def additional_pair_choices(row):
    diagonal = LAYOUTS['diagonal']
    count = len(row['offers'])
    margins = [offer_margin(row, i, diagonal) for i in range(count)]
    first = [offer_margin(row, i, diagonal[:1]) for i in range(count)]
    second = [offer_margin(row, i, diagonal[1:]) for i in range(count)]
    disagreement = [abs(a-b)/2 for a,b in zip(first, second, strict=True)]
    gap = [abs(m - max(0., *margins[:i], *margins[i+1:])) for i, m in enumerate(margins)]
    domain, qid = key(row)
    hash_keys = [sha256(f'{domain}|{qid}|{doc}'.encode()).digest() for doc in row['offers']]
    return dict(boundary_and_disagreement=max(range(count), key=lambda i: disagreement[i]-gap[i]),
                boundary_only=min(range(count), key=gap.__getitem__),
                disagreement_only=max(range(count), key=disagreement.__getitem__),
                hash_control=min(range(count), key=hash_keys.__getitem__))


def freeze_panel(payload):
    frozen, strata = [], defaultdict(list)
    for row in payload['rows']:
        if len(row['offers']) != 4 or any(len(row[m]) != 4 for m in ('normal', 'swapped')):
            raise ValueError(f'Missing rendered candidates for {key(row)}')
        evaluated = dict(domain=row['domain'], qid=row['qid'], offers=row['offers'],
                         effects=[effects(a, b) for a,b in zip(row['normal'],row['swapped'],strict=True)],
                         rankings=dict(current=row['current'], strict_diagonal=decide(row,'normal',approves)))
        margins = {arm:[offer_margin(row, i, views) for i in range(len(row['offers']))] for arm,views in LAYOUTS.items()}
        selected = additional_pair_choices(row)
        for arm,i in selected.items():
            margins[arm] = margins['diagonal'].copy()
            margins[arm][i] = margins['full'][i]
        options = {arm:max(zip(values,row['offers'],strict=True), key=lambda p:p[0]) for arm,values in margins.items()}
        evaluated['extra_pair'] = {arm:row['offers'][i] for arm,i in selected.items()}
        frozen.append(evaluated)
        strata[row['domain']].append((evaluated,options))
    for group in strata.values():
        quota = sum(r['rankings']['current']!=r['rankings']['strict_diagonal'] for r,_ in group)
        for arm in (*LAYOUTS,*PARTIAL):
            ranked = sorted(group, key=lambda pair:pair[1][arm][0], reverse=True)
            for i,(r,options) in enumerate(ranked):
                base = r['rankings']['current']
                r['rankings'][arm] = [*base[:7], options[arm][1], *base[8:]] if i<quota else base
    return dict(rows=frozen, costs=payload['costs'])


def freeze(args):
    live = load(args.live)
    if live['identity']['lock_sha256']!=file_sha(args.lock) or {p:len(x['rows']) for p,x in live['panels'].items()}!=PANELS:
        raise ValueError('Expected the same locked compact layout run')
    save(args.output, dict(panels={p:freeze_panel(x) for p,x in live['panels'].items()},
                           input_sha256=file_sha(args.live), lock_sha256=file_sha(args.lock),
                           model_setup_seconds=live['setup_seconds'], hardware=live['identity']['device'],
                           batch_size=live['identity']['batch_size']))


def freeze_checkpoint(args):
    lock, prior = load(args.lock), load(args.source_lock)
    if file_sha(args.source_lock) not in {s['lock_sha256'] for s in lock['sources'].values()}:
        raise ValueError('The source candidate lock differs from the compact pilot')
    rows = [row for row in prior['rows'] if row['panel']==args.panel]
    if len(rows)!=PANELS[args.panel] or len({key(r) for r in rows})!=len(rows):
        raise ValueError('Unexpected topics in the completed panel')
    files = {mapping:args.checkpoint/f'{args.panel}-{mapping}.json' for mapping in ('normal','swapped')}
    costs, identity = {}, None
    for mapping,file in files.items():
        state = load(file)
        if identity is None:
            identity = state['identity']
        if state['identity']!=identity or identity['lock_sha256']!=file_sha(args.lock):
            raise ValueError('The two mapping checkpoints do not come from the same locked execution')
        expected = lock['panels'][args.panel][mapping]
        if (state['cost']['prompts']!=expected['prompts']
                or state['cost']['prompt_tokens']!=expected['input_tokens']):
            raise ValueError(f'Unexpected prompt or token counters in {mapping}')
        costs[mapping] = state['cost']
        for row,probs in zip(rows,state['rows'],strict=True):
            row[mapping] = probs
    save(args.output, dict(panels={args.panel:freeze_panel(dict(rows=rows,costs=costs))},
                           checkpoint_sha256={m:file_sha(path) for m,path in files.items()},
                           lock_sha256=file_sha(args.lock), model_setup_seconds=None,
                           hardware=identity['device'], batch_size=identity['batch_size']))


def labels_for(rows, panel, args):
    if panel in ('musique','multihop_news'):
        path = args.archive/f'{panel}_external_head_transfer_results_20261211.json.gz'
        previous = {key(r):r for r in load_gzip(path)['rows']}
        if previous.keys()!={key(r) for r in rows} or any(previous[key(r)]['ranks']['current']!=r['rankings']['current'] for r in rows):
            raise ValueError(f'Label coverage or external starting ranks differ on {panel}')
        return {q:set(r['positive_ids']) for q,r in previous.items()}, {q:r['corpus_sha256'] for q,r in previous.items()}, {path.name:file_sha(path)}
    paths = {r['domain']:args.data_root/r['domain']/'qrels_train.txt' for r in rows}
    labels = {d:load_qrels(path) for d,path in paths.items()}
    return {(d,q):labels[d][q] for d,q in map(key,rows)}, {key(r):r['domain'] for r in rows}, {
        f'{d}/qrels_train.txt':file_sha(path) for d,path in paths.items()}


def score_panel(payload, panel, args):
    rows = payload['rows']
    labels, corpora, fingerprints = labels_for(rows,panel,args)
    strata = sorted({r['domain'] for r in rows})
    indices = [np.array([i for i,r in enumerate(rows) if r['domain']==name]) for name in strata]
    support, scores, discrimination, banks = [], defaultdict(list), [], []
    for row in rows:
        d,q = key(row)
        relevant = labels[d,q]
        family = [f'family:{q.rsplit("_",1)[0]}'] if panel.startswith('reserve-') else []
        support.append(dict(corpus_sha256=corpora[d,q],positive_ids=[*family,*('doc:'+doc for doc in sorted(relevant))]))
        for arm in POLICIES:
            scores[arm].append(ndcg_at_k(row['rankings'][arm],relevant))
        incumbent = row['rankings']['current'][7] in relevant
        banks.extend(row['effects'])
        for doc,factors in zip(row['offers'],row['effects'],strict=True):
            challenger = doc in relevant
            if challenger!=incumbent:
                discrimination.append((int(challenger),factors['preference']))
    scores = {a:np.array(values) for a,values in scores.items()}
    intervals = paired_intervals(support,indices,np.column_stack([scores[a]-scores[b] for a,b in CONTRASTS]),
                                 strata,[f'{a}_vs_{b}' for a,b in CONTRASTS])
    actions = {a:dict(edits=sum(r['rankings'][a]!=r['rankings']['current'] for r in rows),
                      helpful=int(np.sum(scores[a]>scores['current'])),
                      harmful=int(np.sum(scores[a]<scores['current']))) for a in POLICIES[1:]}
    if len({v['edits'] for v in actions.values()})!=1:
        raise ValueError('Expected matched edit budgets')
    labels_list, margins = zip(*discrimination,strict=True) if discrimination else ([],[])
    cost = list(payload['costs'].values())
    seconds = sum(c['seconds'] for c in cost)
    n = len(rows)
    calls = dict(current=0, full=16)
    calls.update(dict.fromkeys(('strict_diagonal', 'diagonal', 'fixed_letter_a', 'fixed_second_position'), 8))
    calls.update(dict.fromkeys(PARTIAL, 10))
    return dict(queries=n, strata=strata, label_sha256=fingerprints,
                effects=mechanism(banks), conditional_pairs=len(discrimination),
                conditional_auc=roc_auc_score(labels_list,margins) if len(set(labels_list))==2 else None,
                scores={a:mean(float(s[g].mean()) for g in indices) for a,s in scores.items()},
                actions=actions, intervals=intervals, per_query_scores={a:s.tolist() for a,s in scores.items()},
                simulated_prompts_per_query=calls,
                cost=dict(seconds=seconds, seconds_per_query=seconds/n, gpu_hours_per_1000=seconds/n/3.6,
                          throughput=n/seconds, logical_prompts_per_query=sum(c['prompts'] for c in cost)/n,
                          batches_per_query=sum(c['batches'] for c in cost)/n,
                          input_tokens_per_query=sum(c['prompt_tokens'] for c in cost)/n,
                          peak_allocated_mib=max(c['peak_allocated_mib'] for c in cost),
                          peak_reserved_mib=max(c['peak_reserved_mib'] for c in cost)))


def score(args):
    predictions = load_gzip(args.predictions)
    results = {panel:score_panel(data,panel,args) for panel,data in predictions['panels'].items()}
    save(args.output, dict(panels=results, predictions_sha256=file_sha(args.predictions),
                           hardware=predictions['hardware'], setup_seconds=predictions['model_setup_seconds'],paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    options = (('freeze',('live','lock')), ('freeze-checkpoint',('checkpoint','source-lock','lock')),
               ('score',('predictions','data-root','archive')))
    for name,required in options:
        sub = stages.add_parser(name)
        for option in (*required,'output'):
            sub.add_argument('--'+option,type=Path,required=True)
        if name=='freeze-checkpoint':
            sub.add_argument('--panel',choices=PANELS,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output path')
    {'freeze':freeze,'freeze-checkpoint':freeze_checkpoint,'score':score}[args.stage](args)


if __name__ == '__main__':
    main()
