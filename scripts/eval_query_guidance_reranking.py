"""Test retrieval-guidance candidate pools with one fixed reranker and prompt budget."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from lib_reteco import load_examples
from official.scorer import load_qrels
from score_query_fusion_ce import digest


ARMS = ('original', 'flat_guidance', 'action_rrf', 'action_interleaved', 'uncovered_action')
METHODS = ('ce', 'rrf')
MODEL_SHA = 'd9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286'
RECIPE = {'q_mode': 'full', 'q_cap_words': 0, 'q_tokens': 256, 'window': 250,
          'stride': 192, 'max_length': 510, 'pool': 'max', 'batch': 32, 'doc_window_limit': 1}


def prepare(args):
    retrieval, panel = load(args.retrieval), load(args.panel)
    available = {(r['domain'], r['qid']): r['pools'] for r in retrieval['rows']}
    members = [(r['domain'], r['qid']) for r in panel['rows']]
    domains = list(dict.fromkeys(d for d, _ in members))
    if len(members) != 183 or len(set(members)) != 183 or len(domains) != 13:
        raise ValueError('Expected the frozen 183-question, 13-domain panel')
    questions = {}
    for domain in domains:
        base = args.data_root / domain
        source = retrieval['sources'][domain]
        if any(file_sha(base / name) != source[name] for name in ('examples_train.jsonl', 'documents.jsonl')):
            raise ValueError(f'Inputs differ from the retrieval trial for {domain}')
        ids, texts = load_examples(base, 'train')
        questions[domain] = dict(zip(ids, texts, strict=True))

    rows, pools = [], []
    for domain, qid in members:
        options = available[domain, qid]
        protected = options['original'][:80]
        if set(options) != set(ARMS) or any(len(v) != 100 or len(set(v)) != 100 or v[:80] != protected
                                           for v in options.values()):
            raise ValueError(f'Unequal or malformed candidate pools in {domain}/{qid}')
        docs = list(dict.fromkeys(doc for arm in ARMS for doc in options[arm]))
        rows.append(dict(dataset=domain, domain=domain, qid=qid, query=questions[domain][qid], docs=docs))
        pools.append(dict(domain=domain, qid=qid, pools=options))
    sources = {'retrieval': file_sha(args.retrieval), 'panel': file_sha(args.panel)}
    query_sha = digest([[r['domain'], r['qid'], digest(r['query'])] for r in rows])
    input_sha = digest(rows)
    save(args.inputs, dict(rows=rows, input_sha256=input_sha, query_sha256=query_sha))
    save(args.lock, dict(rows=pools, pool_sha256=digest(pools), input_sha256=input_sha,
                         query_sha256=query_sha, sources=sources))
    print(f'{len(rows)} topics, {sum(len(r["docs"]) for r in rows)} single-window union inputs', flush=True)


def rankings(pool, logits):
    ce = sorted(pool, key=lambda d: (-logits[d], d))
    dense_ranks = {d: i for i, d in enumerate(pool, 1)}
    ce_ranks = {d: i for i, d in enumerate(ce, 1)}
    fused = sorted(pool, key=lambda d: (-(1/(60+dense_ranks[d]) + 1/(60+ce_ranks[d])), d))
    return {'ce': ce[:10], 'rrf': fused[:10]}


def predict(args):
    lock, measured = load(args.lock), load(args.measurement)
    if (lock['pool_sha256'] != digest(lock['rows']) or measured['row_sha256'] != digest(measured['rows'])
            or any(lock[k] != measured[k] for k in ('input_sha256', 'query_sha256'))
            or measured['model_sha256'] != MODEL_SHA or measured['recipe'] != RECIPE):
        raise ValueError('Ranking inputs or fixed model protocol differ from the lock')
    rows = []
    for source, observed in zip(lock['rows'], measured['rows'], strict=True):
        options = source['pools']
        expected = list(dict.fromkeys(d for arm in ARMS for d in options[arm]))
        if (any(source[k] != observed[k] for k in ('domain', 'qid')) or observed['docs'] != expected
                or observed['new_documents'] != len(expected)):
            raise ValueError('The physical union does not match the locked candidates')
        book = dict(zip(expected, observed['documents'], strict=True))
        if any(v['model_inputs'] != 1 or not isfinite(v['score']) for v in book.values()):
            raise ValueError('Expected one finite score per eligible document')
        logits = {d: v['score'] for d, v in book.items()}
        ranks = {arm: rankings(options[arm], logits) for arm in ARMS}
        tokens = {arm: sum(book[d]['input_tokens'] for d in options[arm]) for arm in ARMS}
        rows.append(source | dict(ranks=ranks, prompt_tokens=tokens))
    cost = measured['new_cost']
    if cost['model_inputs'] != sum(len(r['docs']) for r in measured['rows']):
        raise ValueError('Physical model input ledger does not match the union')
    save(args.output, dict(rows=rows, rows_sha256=digest(rows), lock_sha256=file_sha(args.lock),
                          measurement_sha256=file_sha(args.measurement), recipe=RECIPE,
                          model_sha256=MODEL_SHA, cost=cost, paid_api_calls=0))


def evaluate(args):
    predictions = load(args.predictions)
    if predictions['rows_sha256'] != digest(predictions['rows']):
        raise ValueError('Frozen ranks changed')
    paths = {r['domain']: args.data_root/r['domain']/'qrels_train.txt' for r in predictions['rows']}
    labels = {d: load_qrels(p) for d, p in paths.items()}
    contrasts = [(arm, method) for arm in ARMS[1:] for method in METHODS]
    groups, rows, cluster, deltas = defaultdict(list), [], [], []
    for row in predictions['rows']:
        d, q = row['domain'], row['qid']
        positive = labels[d][q]
        ranks, pools = row['ranks'], row['pools']
        baseline = set(pools['original'])
        scores = {arm: {m: ndcg_at_k(ranks[arm][m], positive) for m in METHODS} for arm in ARMS}
        details = {}
        for a, m in contrasts:
            before, after = ranks['original'][m], ranks[a][m]
            new_relevant = (set(pools[a]) - baseline) & positive
            details[f'{a}_{m}'] = movements(before, after, positive) | {
                'new_pool_positives': len(new_relevant), 'new_pool_positives_in_top10': len(new_relevant & set(after)),
                'lost_pool_positives': len((baseline-set(pools[a])) & positive)}
        groups[d].append(len(rows))
        rows.append(dict(domain=d, qid=q, scores=scores, movement=details, prompt_tokens=row['prompt_tokens']))
        cluster.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_', 1)[0]] +
                           ['doc:'+doc for doc in sorted(positive)]))
        deltas.append([scores[a][m] - scores['original'][m] for a, m in contrasts])
    macro = lambda get: mean(mean(get(rows[i]) for i in ids) for ids in groups.values())
    scores = {a: {m: macro(lambda r: r['scores'][a][m]) for m in METHODS} for a in ARMS}
    names = [f'{a}_{m}' for a, m in contrasts]
    intervals = paired_intervals(cluster, [np.asarray(v) for v in groups.values()], np.asarray(deltas),
                                 list(groups), names)
    breakdown = {k: {measure: dict(macro=macro(lambda r: r['movement'][k][measure]),
                                   sum=sum(r['movement'][k][measure] for r in rows))
                     for measure in rows[0]['movement'][k]} for k in names}
    primary = intervals['estimates']['flat_guidance_ce']
    advance = primary['point'] >= .005 and primary['shared_support_ci95'][0] > 0 and min(
        primary['leave_one_collection_out'].values()) > 0
    save(args.output, dict(rows=rows, scores=scores, intervals=intervals, breakdown=breakdown,
                          prediction_sha256=file_sha(args.predictions), cost=predictions['cost'],
                          input_tokens={a: mean(r['prompt_tokens'][a] for r in rows) for a in ARMS},
                          label_sha256={d: file_sha(p) for d, p in paths.items()}, advance=advance))
    print(scores, primary, advance, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    for name, fn, inputs, outputs in (
        ('prepare', prepare, ('retrieval', 'panel', 'data-root'), ('inputs', 'lock')),
        ('predict', predict, ('lock', 'measurement'), ('output',)),
        ('score', evaluate, ('predictions', 'data-root'), ('output',)),
    ):
        parser = sub.add_parser(name)
        for flag in (*inputs, *outputs):
            parser.add_argument('--'+flag, type=Path, required=True)
        parser.set_defaults(run=fn, outputs=outputs)
    args = cli.parse_args()
    if any(getattr(args, flag).exists() for flag in args.outputs):
        cli.error('Use fresh paths for outputs')
    args.run(args)


if __name__ == '__main__':
    main()
