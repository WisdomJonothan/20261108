"""Compare local CE score subtraction to linear and rank-fusion controls."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components
from grade_chronoqa_years import PREDICTIONS as CHRONOQA_REFERENCE
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from prepare_bright_full_pipeline import DOMAINS as BRIGHT_COLLECTIONS
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC


ARMS = ('equal_z', 'local', 'linear', 'rrf', 'ce', 'two_ce', 'placebo', 'residual_only')
CHECKPOINTS = ('zero', 'tuned')
CHRONOQA_VIEWS = ('original', 'resolved')
DISCOUNT = 1 / np.log2(np.arange(10) + 2)


def file_for(dataset, kind):
    return PUBLIC / f'{dataset}_conditional_score_fusion_{kind}_20261205.json.gz'


def apply(docs, dense, rerank, key):
    assert len(docs) == len(set(docs)) == len(dense) == len(rerank) == 100
    d, e = z(np.asarray(dense, dtype=float)), z(np.asarray(rerank, dtype=float))
    assert np.isfinite(d).all() and np.isfinite(e).all()
    distance = np.abs(d[:, None] - d[None, :])
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1, kind='stable')[:, :20]
    assert not np.any(neighbors == np.arange(100)[:, None])
    expected = np.median(e[neighbors], axis=1)
    rho = float(d @ e / len(e))
    shuffled = np.empty_like(expected)
    seed = int.from_bytes(hashlib.sha256(f'conditional-ce-v1|{key}'.encode()).digest()[:8], 'big')
    cycle = np.random.default_rng(seed).permutation(len(e))
    shuffled[cycle] = expected[np.roll(cycle, -1)]
    dense_order = np.argsort(-d, kind='stable')
    ce_order = np.argsort(-e, kind='stable')
    dense_rank = np.argsort(dense_order) + 1
    ce_rank = np.argsort(ce_order) + 1
    values = dict(equal_z=d + e, local=d + e - expected, linear=d + e - rho * d,
                  rrf=1 / (60 + dense_rank) + 1 / (60 + ce_rank), ce=e,
                  two_ce=d + 2 * e, placebo=d + e - shuffled, residual_only=e - expected)
    ranks = {name: [docs[i] for i in np.argsort(-score, kind='stable')[:10]] for name, score in values.items()}
    summary = dict(linear_association=rho, residual_association=float(d @ z(e - expected) / len(e)),
                   median_std=float(expected.std()), residual_std=float((e - expected).std()),
                   linear_median_rms=float(np.sqrt(np.mean((expected - rho * d) ** 2))))
    return ranks, summary


def checked(path, field):
    packet = load(path)
    assert digest(packet['rows']) == packet[field]
    return packet


def native_inputs(root):
    local = root / 'experiments/native-crossfit-20261203'
    assignment = json.loads((PUBLIC / 'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
    assert digest(assignment['rows']) == assignment['sha256']
    assignments = {(r['domain'], r['qid']): (r['fold'], r['component']) for r in assignment['rows']}
    for fold in range(3):
        prefix = f'native_crossfit_fold{fold}'
        reference = checked(PUBLIC / f'{prefix}_rankings_20261203.json.gz', 'sha256')
        retrieval = checked(local / f'fold{fold}' / 'held-retrieval.json.gz', 'sha256')
        assert reference['raw_retrieval_sha256'] == retrieval['sha256']
        banks = [checked(PUBLIC / f'{prefix}_{v}_scores_20261203.json.gz', 'row_sha256') for v in CHECKPOINTS]
        assert [p['row_sha256'] for p in banks] == [reference['score_hashes'][v] for v in CHECKPOINTS]
        for q, old, zero, tuned in zip(retrieval['rows'], reference['rows'], *(v['rows'] for v in banks), strict=True):
            key = q['domain'], q['qid']
            assert key == (old['domain'], old['qid']) == (zero['domain'], zero['qid']) == (tuned['domain'], tuned['qid'])
            docs = q['docs']
            assert docs == old['dense'] == zero['docs'] == tuned['docs']
            split, component = assignments[key]
            assert split == fold
            variants = {v: ([d['score'] for d in bank['documents']], old['ranks'][f'{v}/fusion'])
                        for v, bank in zip(CHECKPOINTS, (zero, tuned), strict=True)}
            source = (f'fold{fold}', reference['sha256'], retrieval['sha256'], *(b['row_sha256'] for b in banks))
            yield dict(domain=q['domain'], qid=q['qid'], component=component, source=source), docs, q['dense'], variants


def bright_inputs(root):
    local = root / 'experiments/bright-full-pipeline-20261202'
    for domain in BRIGHT_COLLECTIONS:
        prefix = f'bright_full_pipeline_{domain}'
        reference = checked(PUBLIC / f'{prefix}_rankings_20261202.json.gz', 'sha256')
        retrieval = checked(local / domain / 'retrieval.json.gz', 'sha256')
        assert reference['retrieval_sha256'] == retrieval['sha256']
        banks = [checked(PUBLIC / f'{prefix}_{v}_scores_20261202.json.gz', 'row_sha256') for v in CHECKPOINTS]
        assert [p['row_sha256'] for p in banks] == [reference['score_sha256'][v] for v in CHECKPOINTS]
        for q, old, zero, tuned in zip(retrieval['rows'], reference['rows'], *(v['rows'] for v in banks), strict=True):
            assert q['qid'] == old['qid'] == zero['qid'] == tuned['qid']
            assert q['docs'] == zero['docs'] == tuned['docs']
            docs = q['pools']['frozen']
            index = {d: i for i, d in enumerate(q['docs'])}
            selected = [index[d] for d in docs]
            variants = {v: ([bank['documents'][i]['score'] for i in selected], old['ranks'][f'frozen/{v}_fusion'])
                        for v, bank in zip(CHECKPOINTS, (zero, tuned), strict=True)}
            source = (domain, reference['sha256'], retrieval['sha256'], *(b['row_sha256'] for b in banks))
            yield dict(domain=domain, qid=q['qid'], source=source), docs, [q['dense']['frozen'][i] for i in selected], variants


def chronoqa_inputs(root):
    local = root / 'experiments/chronoqa-temporal-20261203'
    reference = checked(CHRONOQA_REFERENCE, 'sha256')
    retrieval = checked(local / 'retrieval.json.gz', 'sha256')
    bank = checked(local / 'scores.json.gz', 'row_sha256')
    assert reference['source_hashes']['search'] == retrieval['sha256']
    assert reference['source_hashes']['scores'] == bank['row_sha256']
    lookup = {r['qid']: r['views'] for r in reference['rows']}
    rows = {}
    for q, ce in zip(retrieval['rows'], bank['rows'], strict=True):
        qid, view = q['qid'], q['view']
        assert ce['qid'] == f'{qid}-{view}'
        if view == 'original':
            rows[qid] = (q['docs'][:100], q['scores'][:100], {})
        if view in CHRONOQA_VIEWS:
            docs, _, variants = rows[qid]
            assert ce['docs'] == docs
            variants[view] = ([x['score'] for x in ce['documents']], lookup[qid][view]['fused'])
    for qid, (docs, dense, variants) in rows.items():
        assert set(variants) == set(CHRONOQA_VIEWS)
        source = ('ChronoQA', reference['sha256'], retrieval['sha256'], bank['row_sha256'])
        yield dict(domain='ChronoQA', qid=qid, source=source), docs, dense, variants


def multihop_inputs(root, dataset):
    local = root / 'experiments/probe-bge-confirmation-20261202' / dataset
    reference = checked(PUBLIC / f'boundary_replication_{dataset}_rankings_20261203.json.gz', 'sha256')
    retrieval = checked(PUBLIC / f'probe_bge_confirmation_{dataset}_retrieval_20261202.json.gz', 'sha256')
    old_tuned = checked(PUBLIC / f'probe_bge_confirmation_{dataset}_rankings_20261202.json.gz', 'sha256')
    assert old_tuned['retrieval_sha256'] == retrieval['sha256']
    zero = checked(PUBLIC / f'boundary_replication_{dataset}_zero_scores_20261203.json.gz', 'row_sha256')
    tuned = checked(local / 'ce.private.json.gz', 'row_sha256')
    banks = (zero, tuned)
    assert [b['row_sha256'] for b in banks] == [reference[f'{v}_scores_sha256'] for v in CHECKPOINTS]
    assert tuned['row_sha256'] == old_tuned['ce_sha256']
    stamp = (dataset, reference['sha256'], retrieval['sha256'], *(b['row_sha256'] for b in banks))
    for q, old, a, b in zip(retrieval['rows'], reference['rows'], *(v['rows'] for v in banks), strict=True):
        assert q['qid'] == old['qid'] == a['qid'] == b['qid']
        assert q['docs'] == a['docs'] == b['docs']
        docs = q['pools']['original']
        assert docs == old['dense']
        index = {d: i for i, d in enumerate(q['docs'])}
        positions = [index[d] for d in docs]
        variants = {v: ([bank['documents'][i]['score'] for i in positions], old['ranks'][v])
                    for v, bank in zip(CHECKPOINTS, (a, b), strict=True)}
        yield dict(domain=q['domain'], qid=q['qid'], source=stamp), docs, [q['dense'][i] for i in positions], variants


INPUTS = dict(native=native_inputs, bright=bright_inputs, chronoqa=chronoqa_inputs,
              musique=lambda root: multihop_inputs(root, 'musique'),
              multihop_news=lambda root: multihop_inputs(root, 'multihop_news'))
COUNTS = dict(native=1211, bright=1384, chronoqa=230, musique=192, multihop_news=42)


def freeze(root, dataset):
    start = perf_counter()
    rows = []
    sources = {}
    seconds = 0.0
    for identity, docs, dense, variants in INPUTS[dataset](root):
        name, reference, retrieval, *scores = identity.pop('source')
        current = dict(reference=reference, retrieval=retrieval, ce_scores=scores)
        assert sources.setdefault(name, current) == current
        record = dict(**identity, ranks={}, shapes={}, candidates_sha256=digest(docs))
        for model, (logits, original_ranking) in variants.items():
            tick = perf_counter()
            ranks, shapes = apply(docs, dense, logits, identity['qid'])
            seconds += perf_counter() - tick
            assert ranks['equal_z'] == original_ranking[:10], (dataset, identity, model)
            record['ranks'][model] = ranks
            record['shapes'][model] = shapes
        rows.append(record)
    assert len(rows) == len({(r['domain'], r['qid']) for r in rows}) == COUNTS[dataset]
    save(file_for(dataset, 'ranks'), dict(rows=rows, sha256=digest(rows), sources=sources,
                                        recipe_sha256=file_sha(Path(__file__)),
                                        equal_z_replayed=len(rows) * len(rows[0]['ranks']), seconds=seconds,
                                        wall_seconds=perf_counter() - start, additional_model_calls=0,
                                        additional_input_tokens=0))
    print('Locked and replayed', dataset, len(rows), flush=True)


def judgments(root, dataset, data):
    if dataset == 'native':
        labels = label_bank(data, root / 'data/track1_tempo', None, 'reteco')
        return dict(labels), {}, None
    if dataset in ('musique', 'multihop_news'):
        base = root / 'data/external_evidence_20261129'
        lock = json.loads((PUBLIC / 'probe_bge_confirmation_lock_20261202.json').read_text(encoding='utf8'))['datasets'][dataset]
        path = base / ('musique-dev.jsonl' if dataset == 'musique' else 'news-queries.json')
        assert file_sha(path) == lock['source_sha256']
        labels = label_bank(data, None, base, dataset)
        replication = json.loads((PUBLIC / 'boundary_multihop_replication_lock_20261203.json').read_text(encoding='utf8'))
        corpus_id = replication['datasets'][dataset]['corpus_sha256']
        meta = {key: {'corpus_sha256': corpus_id} for key in labels}
        return dict(labels), meta, file_sha(path)
    if dataset == 'bright':
        path = root / 'experiments/bright-full-pipeline-20261202/graded-query-metrics.private.json.gz'
        packet = checked(path, 'sha256')
    else:
        path = PUBLIC / 'chronoqa_year_results_20261203.json.gz'
        packet = load(path)
        assert packet['prediction_sha256'] == load(CHRONOQA_REFERENCE)['sha256']
    records = {(r.get('domain', 'ChronoQA'), r['qid']): r for r in packet['rows']}
    assert set(records) == {(r['domain'], r['qid']) for r in data}
    return {key: set(r['positive_ids']) for key, r in records.items()}, records, file_sha(path)


def allocate(base, changed, positive):
    idcg = DISCOUNT[:len(positive)].sum()
    if idcg == 0:
        return [0., 0.]
    old, new = ({d: w / idcg for d, w in zip(rank, DISCOUNT, strict=True) if d in positive} for rank in (base, changed))
    added = sum(new[d] for d in new.keys() - old.keys()) - sum(old[d] for d in old.keys() - new.keys())
    shifted = sum(new[d] - old[d] for d in old.keys() & new.keys())
    return [float(added), float(shifted)]


def summarize(rows, models, dataset):
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i, r in enumerate(rows) if r['domain'] == d]) for d in domains]
    table = {model: {arm: np.array([r['scores'][model][arm] for r in rows]) for arm in ARMS} for model in models}
    macro = {model: {a: float(np.mean([v[g].mean() for g in groups])) for a, v in values.items()}
             for model, values in table.items()}
    names, delta = [], []
    for model, values in table.items():
        for control in ('equal_z', 'linear', 'placebo', 'rrf', 'two_ce'):
            names.append(f'{model}/local_minus_{control}')
            delta.append(values['local'] - values[control])
    names.append('local_gain_change_between_views')
    a, b = [table[m]['local'] - table[m]['equal_z'] for m in models]
    delta.append(b - a)
    cluster = [r['component'] for r in rows] if dataset == 'native' else components(rows)
    effects = np.column_stack(delta)
    contrasts = paired_intervals(rows, groups, effects, domains, names, cluster)
    secondary = paired_intervals(rows, groups, np.column_stack([table[m]['ce'] - table[m]['equal_z'] for m in models]),
                                 domains, [f'{m}/ce_minus_equal_z' for m in models], cluster)
    shape = {model: {field: float(np.mean([r['shapes'][model][field] for r in rows]))
                     for field in rows[0]['shapes'][model]} for model in models}
    decomposition = {model: np.mean([np.mean([rows[i]['attribution'][model] for i in g], axis=0)
                                     for g in groups], axis=0).tolist() for model in models}
    counts = {model: dict(top10_member_changes=sum(r['membership_changed'][model] for r in rows),
                          improved=int((table[model]['local'] > table[model]['equal_z'] + 1e-12).sum()),
                          worsened=int((table[model]['local'] < table[model]['equal_z'] - 1e-12).sum()))
              for model in models}
    return dict(macro=macro, contrasts=contrasts, ce_only_secondary=secondary, score_shape=shape, local_attribution=decomposition,
                counts=counts, queries=len(rows), effects_by_domain={d: dict(zip(names, effects[g].mean(0).tolist()))
                                                                   for d, g in zip(domains, groups, strict=True)})


def grade(root, dataset):
    packet = checked(file_for(dataset, 'ranks'), 'sha256')
    gold, historical, gold_sha = judgments(root, dataset, packet['rows'])
    rows = []
    models = tuple(packet['rows'][0]['ranks'])
    for row in packet['rows']:
        key = row['domain'], row['qid']
        positive = gold[key]
        history = historical.get(key, {})
        metrics, decomposition, changed = {}, {}, {}
        for model, ranks in row['ranks'].items():
            metrics[model] = {a: ndcg_at_k(r, positive) for a, r in ranks.items()}
            decomposition[model] = allocate(ranks['equal_z'], ranks['local'], positive)
            changed[model] = set(ranks['equal_z']) != set(ranks['local'])
            a, b = decomposition[model]
            assert abs(a + b - (metrics[model]['local'] - metrics[model]['equal_z'])) < 1e-12
            if dataset == 'bright':
                assert abs(metrics[model]['equal_z'] - history['ndcg10'][f'frozen/{model}_fusion']) < 1e-12
            if dataset == 'chronoqa':
                assert abs(metrics[model]['equal_z'] - history['metrics'][f'fused/{model}/ndcg']) < 1e-12
        rows.append(dict(domain=key[0], qid=key[1], component=row.get('component'), positive_ids=sorted(positive),
                         corpus_sha256=history.get('corpus_sha256', key[0]), scores=metrics, attribution=decomposition,
                         membership_changed=changed, shapes=row['shapes'],
                         overlap=bool(history.get('native_exact_overlap') or history.get('lexical_source_overlap'))))
    summary = summarize(rows, models, dataset)
    report = dict(rows=rows, full=summary, rankings_sha256=packet['sha256'], judgment_file_sha256=gold_sha)
    if dataset == 'bright':
        clean = [r for r in rows if not r['overlap']]
        assert len(clean) == 1377
        report['without_native_query_overlap'] = summarize(clean, models, dataset)
    save(file_for(dataset, 'results'), report)
    print(dataset, summary['macro'], flush=True)


def check(dataset):
    import pytrec_eval

    prediction = checked(file_for(dataset, 'ranks'), 'sha256')
    report = load(file_for(dataset, 'results'))
    assert report['rankings_sha256'] == prediction['sha256']
    records = report['rows']
    assert [r['qid'] for r in records] == [r['qid'] for r in prediction['rows']]
    qrels = {str(i): {doc: 1 for doc in r['positive_ids']} for i, r in enumerate(records)}
    oracle = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10'})
    largest = 0.
    for model in records[0]['scores']:
        for arm in ARMS:
            rankings = {str(i): {doc: 10 - j for j, doc in enumerate(r['ranks'][model][arm])}
                        for i, r in enumerate(prediction['rows'])}
            actual = oracle.evaluate(rankings)
            assert len(actual) == len(records)
            largest = max(largest, max(abs(actual[str(i)]['ndcg_cut_10'] - r['scores'][model][arm])
                                         for i, r in enumerate(records)))
    assert largest < 1e-12
    changes = {}
    for mode in records[0]['scores']:
        groups = {}
        added = removed = 0
        for row, pred in zip(records, prediction['rows'], strict=True):
            assert row['domain'] == pred['domain']
            gold = set(row['positive_ids'])
            before, after = (pred['ranks'][mode][a] for a in ('equal_z', 'ce'))
            amounts = allocate(before, after, gold)
            assert abs(sum(amounts) - (row['scores'][mode]['ce'] - row['scores'][mode]['equal_z'])) < 1e-12
            groups.setdefault(row['domain'], []).append(amounts)
            added += len((set(after) - set(before)) & gold)
            removed += len((set(before) - set(after)) & gold)
        membership, order = np.mean([np.mean(x, axis=0) for x in groups.values()], axis=0).tolist()
        changes[mode] = dict(macro_membership=membership, macro_order=order, positive_entries=added, positive_exits=removed)
    checks = dict(queries=len(records), policies=len(ARMS), modes=len(records[0]['scores']),
                  max_score_error=largest, result_sha256=file_sha(file_for(dataset, 'results')),
                  rankings_sha256=prediction['sha256'], ce_only_minus_equal_z=changes)
    output = PUBLIC / f'{dataset}_conditional_score_fusion_replay_20261205.json'
    output.write_text(json.dumps(checks, indent=2) + '\n', encoding='utf8')
    print(dataset, checks, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'grade', 'check'))
    cli.add_argument('dataset', choices=tuple(INPUTS))
    cli.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    args = cli.parse_args()
    with threadpool_limits(limits=4):
        if args.stage == 'check':
            check(args.dataset)
        else:
            action = freeze if args.stage == 'freeze' else grade
            action(args.root, args.dataset)
