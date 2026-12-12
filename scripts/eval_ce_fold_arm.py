"""Compare held-out cross-encoder score archives on one RETECO fold.

Each archive is a score packet with `rows`, each row carrying `docs` and
`documents` (one entry per doc, with `score`). The gold labels come from the
official qrels_train files. nDCG@10 uses binary relevance and all judged
relevant documents in the ideal DCG, matching the repository's domain-macro
convention: average queries within each domain, then average the 13 domains.
"""
import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def load_qrels(data_root, split='train'):
    qrels = {}
    for domain_dir in sorted(Path(data_root).iterdir()):
        path = domain_dir / f'qrels_{split}.txt'
        if not path.exists():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            qid, _, docid, rel = line.split()
            qrels.setdefault(qid, {})[docid] = int(rel)
    return qrels


def ndcg10(docs, scores, gold):
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))[:10]
    dcg = sum(1.0 / math.log2(rank + 2) for rank, i in enumerate(order) if gold.get(docs[i], 0) > 0)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(gold), 10)))
    return dcg / ideal if ideal else 0.0


def load_arm(path, qrels):
    packet = load(path)
    out = {}
    for row in packet['rows']:
        qid = row['qid']
        docs = row['docs']
        scores = [float(d['score']) for d in row['documents']]
        if len(docs) != len(scores):
            raise ValueError(f'{qid}: docs/scores length mismatch')
        out[qid] = {
            'domain': row['domain'],
            'ndcg': ndcg10(docs, scores, qrels.get(qid, {})),
        }
    return out


def macro(per_query, qids):
    by_domain = defaultdict(list)
    for qid in qids:
        by_domain[per_query[qid]['domain']].append(per_query[qid]['ndcg'])
    domain_means = {d: float(np.mean(v)) for d, v in sorted(by_domain.items())}
    return float(np.mean(list(domain_means.values()))), domain_means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', action='append', required=True,
                    help='score archive; may repeat')
    ap.add_argument('--names', action='append', required=True,
                    help='display name for each score archive')
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bootstrap', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=20261213)
    args = ap.parse_args()
    if len(args.scores) != len(args.names):
        raise SystemExit('--scores and --names must have equal length')
    qrels = load_qrels(args.data_root, args.split)
    arms = [load_arm(p, qrels) for p in args.scores]
    common = sorted(set.intersection(*(set(a) for a in arms)))
    if len(common) != len(arms[0]):
        raise SystemExit(f'fold mismatch: common={len(common)} first={len(arms[0])}')
    result = {'n_queries': len(common), 'split': args.split, 'arms': {}, 'pairwise': {}}
    per_query = {}
    for name, arm in zip(args.names, arms):
        m, dm = macro(arm, common)
        result['arms'][name] = {'domain_macro_ndcg10': m, 'per_domain': dm}
        per_query[name] = np.array([arm[q]['ndcg'] for q in common])
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(common), size=(args.bootstrap, len(common)))
    for i, a in enumerate(args.names):
        for b in args.names[i + 1:]:
            delta = per_query[a] - per_query[b]
            boot = delta[idx].mean(axis=1)
            by_domain = defaultdict(list)
            for qid, d in zip(common, delta):
                by_domain[arms[0][qid]['domain']].append(float(d))
            result['pairwise'][f'{a}_minus_{b}'] = {
                'mean_query_delta': float(delta.mean()),
                'bootstrap_95ci': [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                'positive_queries': int((delta > 0).sum()),
                'negative_queries': int((delta < 0).sum()),
                'per_domain_delta': {d: float(np.mean(v)) for d, v in sorted(by_domain.items())},
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding='utf-8')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
