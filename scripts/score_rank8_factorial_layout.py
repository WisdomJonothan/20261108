"""Freeze placements and score the crossed position and answer-letter experiment."""

import argparse
from collections import defaultdict
from math import log
from pathlib import Path
from statistics import mean, median

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_head_evidence_gate import approves
from audit_retained_evidence_pair import decide, descriptor, key
from conditional_residual_retrieval import file_sha, load as load_gzip, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_anchor_inference import load


LAYOUTS = {
    'diagonal': (('normal', 'fwd'), ('normal', 'rev')),
    'fixed_letter_a': (('swapped', 'fwd'), ('normal', 'rev')),
    'fixed_second_position': (('normal', 'fwd'), ('swapped', 'fwd')),
    'full': (('normal', 'fwd'), ('normal', 'rev'), ('swapped', 'fwd'), ('swapped', 'rev')),
}
PANELS = ('reserve-109', 'reserve-242')
CONTRASTS = [(arm, 'archived') for arm in LAYOUTS] + [(a, 'diagonal') for a in LAYOUTS if a != 'diagonal']


def effects(normal, swapped):
    def odds(distribution):
        return log(max(distribution['challenger'], 1e-300)) - log(max(distribution['incumbent'], 1e-300))

    b_second, a_first = (odds(normal[d]) for d in ('fwd', 'rev'))
    a_second, b_first = (odds(swapped[d]) for d in ('fwd', 'rev'))
    return dict(preference=mean((b_second, a_first, a_second, b_first)),
                first_minus_second=(a_first + b_first - a_second - b_second)/2,
                a_minus_b=(a_first + a_second - b_first - b_second)/2,
                interaction=(a_first + b_second - a_second - b_first)/2)


def offer_margin(row, offer_index, readings):
    probabilities = [row[mapping][offer_index][direction] for mapping, direction in readings]
    pooled = {name: mean(view[name] for view in probabilities) for name in ('challenger', 'incumbent', 'abstain')}
    return pooled['challenger'] - max(pooled['incumbent'], pooled['abstain'])


def freeze(args):
    observed = load(args.live)
    lock = load(args.lock)
    archived = load_gzip(args.archived)
    if (observed['lock_sha256'] != file_sha(args.lock) or observed['smoke'] or lock['smoke'] or not archived['pinned']
            or observed['model_sha256'] != archived['model_sha256']
            or observed['tokenizer_sha256'] != lock['tokenizer_sha256']
            or archived['lock_sha256'] != lock['source_lock_sha256']):
        raise ValueError('Use the full pinned layout run and its immutable inputs')
    prior = {key(r): r for r in archived['rows']}
    if len(prior) != 351 or {key(r) for r in observed['rows']} != prior.keys() or len(observed['rows']) != 351:
        raise ValueError('Expected the same 351 distinct queries')
    rows, grouped = [], defaultdict(list)
    for row in observed['rows']:
        old = prior[key(row)]
        if descriptor(row) != descriptor(old) or any(len(row[m]) != 4 for m in ('normal', 'swapped')):
            raise ValueError(f'Candidates changed for {key(row)}')
        out = dict(domain=row['domain'], qid=row['qid'], panel=row['panel'],
                   current=row['current'], archived=decide(old, 'direct', approves),
                   offers=[dict(docid=doc, archived_approved=approves(old['direct'][i]),
                                **effects(row['normal'][i], row['swapped'][i]))
                           for i, doc in enumerate(row['offers'])])
        best = {arm: max(((offer_margin(row, i, layouts), doc) for i, doc in enumerate(row['offers'])),
                         key=lambda pair: pair[0]) for arm, layouts in LAYOUTS.items()}
        rows.append(out)
        grouped[row['domain'], row['panel']].append((out, best))
    for group in grouped.values():
        quota = sum(row['archived'] != row['current'] for row, _ in group)
        for arm in LAYOUTS:
            ordered = sorted(group, key=lambda pair: pair[1][arm][0], reverse=True)
            for i, (row, best) in enumerate(ordered):
                base = row['current']
                row[arm] = [*base[:7], best[arm][1], *base[8:]] if i < quota else base
    save(args.output, dict(rows=rows, input_sha256=file_sha(args.live), lock_sha256=file_sha(args.lock),
                           archived_sha256=file_sha(args.archived), costs=observed['costs']))


def mechanism(offers):
    return {field: dict(median=median(o[field] for o in offers),
                        median_absolute=median(abs(o[field]) for o in offers), positive=sum(o[field]>0 for o in offers))
            for field in ('preference', 'first_minus_second', 'a_minus_b', 'interaction')}


def summarize(rows, labels, stage):
    domains = sorted({r['domain'] for r in rows})
    indices = [np.array([i for i, r in enumerate(rows) if r['domain']==domain]) for domain in domains]
    support = []
    for r in rows:
        d, q = key(r)
        relevant = labels[d][q]
        support.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0],
                                                         *('doc:'+doc for doc in sorted(relevant))]))
    arms = ('current', 'archived', *LAYOUTS)
    scores = {arm: np.array([ndcg_at_k(r[arm], labels[r['domain']][r['qid']]) for r in rows]) for arm in arms}
    estimates = paired_intervals(support, indices, np.column_stack([scores[a]-scores[b] for a,b in CONTRASTS]),
                                 domains, [f'{a}_vs_{b}' for a,b in CONTRASTS])
    actions = {}
    for arm in arms[1:]:
        helped = [r for i, r in enumerate(rows) if scores[arm][i]>scores['current'][i]]
        actions[arm] = dict(edits=sum(r[arm]!=r['current'] for r in rows), helpful=len(helped),
                            harmful=int(np.sum(scores[arm]<scores['current'])),
                            recovered_one_order=sum(stage[key(r)]=='only_one_order' for r in helped),
                            helpful_already_approved=sum(any(o['docid']==r[arm][7] and o['archived_approved']
                                                               for o in r['offers']) for r in helped))
    if len({a['edits'] for a in actions.values()}) != 1:
        raise ValueError('Every policy must use the fixed edit count')
    offers = [o for row in rows for o in row['offers']]
    return dict(queries=len(rows), actions=actions, intervals=estimates, effects=mechanism(offers),
                ndcg={a: float(np.mean([s[group].mean() for group in indices])) for a,s in scores.items()})


def score(args):
    frozen = load_gzip(args.predictions)
    paths = {r['domain']: args.data_root/r['domain']/'qrels_train.txt' for r in frozen['rows']}
    labels = {d: load_qrels(path) for d,path in paths.items()}
    stage = {key(r): r['arms']['direct']['stage'] for r in load_gzip(args.decision_path)['rows']}
    panels = {name: summarize([r for r in frozen['rows'] if r['panel']==name or name=='pooled'], labels, stage)
              for name in ('pooled', *PANELS)}
    contrasts = ('full_vs_archived', 'full_vs_diagonal')
    advance = all(panels['pooled']['intervals']['estimates'][name]['shared_support_ci95'][0]>0
                  and all(panels[p]['intervals']['estimates'][name]['point']>0 for p in PANELS) for name in contrasts)
    save(args.output, dict(panels=panels, advance=advance, provenance=dict(predictions=file_sha(args.predictions),
         decision_path=file_sha(args.decision_path), qrels={d: file_sha(p) for d,p in sorted(paths.items())}),
         costs=frozen['costs']))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for name, required in (('freeze', ('live', 'archived', 'lock')),
                           ('score', ('predictions', 'data-root', 'decision-path'))):
        sub = stages.add_parser(name)
        for option in (*required, 'output'):
            sub.add_argument('--'+option, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (freeze if args.stage=='freeze' else score)(args)


if __name__ == '__main__':
    main()
