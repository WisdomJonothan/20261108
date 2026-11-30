"""Freeze a fixed-CE candidate/scoring factorial before reading external labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from check_head_release import label_bank
from fuse_scores import norm
from ir_metrics import ndcg_at_k
from query_seed_statistics import joint_effect
from replay_independent_evidence_tail import digest, read, write


SEEDS = (431, 432, 433)
MODELS = ('pooled', 'positive_guard', 'kl_guard')
CELLS = ('score_only', 'candidate_only', 'joint')


def freeze(args):
    inputs, cache = read(args.inputs), read(args.ce_cache)
    if (digest(inputs['rows']) != inputs['input_sha256'] or digest(cache['rows']) != cache['row_sha256'] or
            inputs['query_sha256'] != cache['query_sha256']):
        raise ValueError('The frozen CE inputs or scores changed')
    indexed = {(r['dataset'], r['domain'], r['qid']): r for r in cache['rows']}
    output = []
    for row in inputs['rows']:
        scored = indexed[row['dataset'], row['domain'], row['qid']]
        if set(scored['docs']) != set(row['docs']) or scored['query_sha256'] != digest(row['query']):
            raise ValueError('The CE cache has different documents or query text')
        book = dict(zip(scored['docs'], scored['documents']))
        if (any(len(v) != len(row['docs']) or not np.isfinite(v).all() for v in row['dense_scores'].values()) or
                any(len(v) != 100 or len(set(v)) != 100 for v in row['candidate_sets'].values())):
            raise ValueError('Expected finite union scores and exactly 100 distinct candidates per arm')
        dense = {a: dict(zip(row['docs'], values)) for a, values in row['dense_scores'].items()}
        ranks, logical = {}, {}

        def ranking(pool, score, name, encoder_inputs):
            docs = row['candidate_sets'][pool]
            ce = np.array([book[d]['score'] for d in docs])
            fused = ce if score is None else norm([dense[score][d] for d in docs], 'z')+norm(ce, 'z')
            order = np.argsort(-fused) if score is None else sorted(range(len(docs)), key=lambda i: -fused[i])
            ranks[name] = [docs[i] for i in order]
            lengths = [length for d in docs for length in book[d]['window_input_lengths']]
            logical[name] = {'query_model_inputs': encoder_inputs, 'ce_documents': len(docs),
                             'ce_model_inputs': len(lengths), 'ce_forward_batches': (len(lengths)+31)//32,
                             'ce_input_tokens': sum(lengths),
                             'ce_padded_tokens': sum(max(lengths[i:i+32])*len(lengths[i:i+32])
                                                     for i in range(0, len(lengths), 32))}

        ranking('frozen', 'frozen', 'frozen_fused', 1)
        ranking('frozen', None, 'frozen_ce', 1)
        for model in MODELS:
            for seed in SEEDS:
                arm = f'{model}_s{seed}'
                ranking(arm, None, arm+'_ce', 1)
                ranking('frozen', arm, arm+'_score_only', 2)
                ranking(arm, 'frozen', arm+'_candidate_only', 2)
                ranking(arm, arm, arm+'_joint', 1)
        output.append({k: row[k] for k in ('dataset', 'domain', 'qid')} |
                      {'rankings': ranks, 'logical_cost': logical})
    write(args.output, {'rows': output, 'rank_sha256': digest(output), 'query_sha256': inputs['query_sha256'],
                        'input_sha256': inputs['input_sha256'], 'ce_row_sha256': cache['row_sha256'],
                        'model_sha256': cache['model_sha256'], 'recipe': cache['recipe'],
                        'shared_cache_cost': {'new': cache['new_cost'], 'inherited': cache['inherited_cache']},
                        'family': 'frozen dense plus tuned BGE equal-z paper pipeline', 'seeds': SEEDS})
    print('Frozen factorial fusion rankings', len(output), digest(output), flush=True)


def grade(args):
    bank = read(args.ranks)
    if digest(bank['rows']) != bank['rank_sha256']:
        raise ValueError('The fused prediction matrix changed')
    panels = {}
    for dataset in ('musique', 'multihop_news'):
        rows = [r for r in bank['rows'] if r['dataset'] == dataset]
        gold = label_bank(rows, None, args.external, dataset)
        scores = defaultdict(lambda: defaultdict(list))
        recalls = defaultdict(lambda: defaultdict(list))
        effects = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        cost = defaultdict(lambda: defaultdict(list))
        for row in rows:
            domain, qid = row['domain'], row['qid']
            values = {a: ndcg_at_k(v, gold[domain, qid], 10) for a, v in row['rankings'].items()}
            for arm, value in values.items():
                scores[arm][domain].append(value)
                relevant = gold[domain, qid]
                recalls[arm][domain].append(len(set(row['rankings'][arm][:100]) & relevant)/len(relevant)
                                             if relevant else 0.)
                for metric, n in row['logical_cost'][arm].items():
                    cost[arm][metric].append(n)
            for model in MODELS:
                for cell in ('ce', *CELLS):
                    reference = 'frozen_ce' if cell == 'ce' else 'frozen_fused'
                    delta = [values[f'{model}_s{s}_{cell}']-values[reference] for s in SEEDS]
                    effects[model+'_'+cell+'_vs_frozen'][domain][qid].append(delta)
            for a, b in (('positive_guard', 'pooled'), ('positive_guard', 'kl_guard'), ('kl_guard', 'pooled')):
                for cell in ('ce', *CELLS):
                    delta = [values[f'{a}_s{s}_{cell}']-values[f'{b}_s{s}_{cell}'] for s in SEEDS]
                    effects[a+'_'+cell+'_vs_'+b][domain][qid].append(delta)
        panels[dataset] = {'queries': len(rows),
                           'ndcg10': {a: float(np.mean([np.mean(v) for v in groups.values()])) for a, groups in scores.items()},
                           'recall100': {a: float(np.mean([np.mean(v) for v in groups.values()])) for a, groups in recalls.items()},
                           'effects': {name: joint_effect(v) for name, v in effects.items()},
                           'logical_cost_per_query': {a: {m: float(np.mean(v)) for m, v in metrics.items()}
                                                      for a, metrics in cost.items()}}
    write(args.output, {k: v for k, v in bank.items() if k != 'rows'} | {'panels': panels})
    for name, panel in panels.items():
        print(name, 'frozen fused', round(panel['ndcg10']['frozen_fused'], 6),
              {m: round(panel['effects'][m+'_joint_vs_frozen']['point'], 6) for m in MODELS}, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    rank = commands.add_parser('rank')
    rank.add_argument('--inputs', type=Path, required=True)
    rank.add_argument('--ce-cache', type=Path, required=True)
    score = commands.add_parser('grade')
    score.add_argument('--ranks', type=Path, required=True)
    score.add_argument('--external', type=Path, required=True)
    for parser in (rank, score):
        parser.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use fresh outputs')
    (freeze if args.command == 'rank' else grade)(args)


if __name__ == '__main__':
    main()
