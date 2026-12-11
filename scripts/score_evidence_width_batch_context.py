"""Score previously frozen same-candidate batch contrasts on RETECO TRAIN."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_pinned_pointwise_models import read, sha, write
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


def score(frozen, data_root):
    rows = read(frozen)['rows']
    paths = {d: data_root/d/'qrels_train.txt' for d in sorted({r['domain'] for r in rows})}
    if len(rows) != 109 or len(paths) != 4 or len({(r['domain'], r['qid']) for r in rows}) != len(rows):
        raise ValueError('Expected the frozen 109-question direct-grade audit')
    labels = {d: load_qrels(p) for d, p in paths.items()}
    groups, supports, outcomes = defaultdict(list), [], []
    for i, row in enumerate(rows):
        domain, qid = row['domain'], row['qid']
        gold = labels[domain][qid]
        groups[domain].append(i)
        family = qid.rsplit('_', 1)[0]
        supports.append({'corpus_sha256': domain, 'positive_ids': [f'family:{family}', *('doc:'+d for d in sorted(gold))]})
        outcomes.append(dict(domain=domain, qid=qid, physical_14=ndcg_at_k(row['final_14'], gold),
                             prefix_14=ndcg_at_k(row['final_60'], gold)))
    values = np.asarray([[r['physical_14'], r['prefix_14']] for r in outcomes])
    delta = values[:, 0] - values[:, 1]
    grouped = [np.asarray(indices) for indices in groups.values()]
    interval = paired_intervals(supports, grouped, delta[:, None], list(groups), ['physical_vs_prefix'])
    macro = np.mean([values[ids].mean(axis=0) for ids in grouped], axis=0)
    return {'scores': dict(zip(('physical_14', 'prefix_14'), macro.tolist(), strict=True)),
            'intervals': interval, 'queries_with_score_changes': int(np.count_nonzero(delta)), 'rows': outcomes,
            'prediction_sha256': sha(frozen), 'label_sha256': {f'{d}/{p.name}': sha(p) for d,p in paths.items()},
            'added_model_calls': 0, 'added_prompt_tokens': 0, 'added_gpu_seconds': 0, 'paid_api_calls': 0}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('frozen', 'data-root', 'output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    result = score(args.frozen, args.data_root)
    write(args.output, result)
    print(result['scores'], result['intervals']['estimates']['physical_vs_prefix']['shared_support_ci95'])


if __name__ == '__main__':
    main()
