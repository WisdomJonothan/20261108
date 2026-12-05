"""Freeze and score the registered fixed-candidate boundary training replications."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from grade_boundary_fusion import RANKS
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from prepare_boundary_fusion import LOCK
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC, transform, unit


SEEDS = (431, 17, 2027)
RANK_OUTPUT = PUBLIC / 'native_boundary_seed_replication_ranks_20261205.json.gz'
RESULT_OUTPUT = PUBLIC / 'native_boundary_seed_replication_results_20261205.json.gz'
INVENTORY = PUBLIC / 'native_minimum_evidence_inventory_20261203.json.gz'
CHECK_OUTPUT = PUBLIC / 'native_boundary_seed_replication_replay_20261205.json'


def read_checkpoints(features, domain, keys, manifest):
    models, records = {}, {}
    train = [i for i, key in enumerate(keys) if key[0] != domain]
    fit_key_hash = digest([keys[i] for i in train])
    training_index = {d: item['vector_sha256'] for d, item in manifest['corpus'].items() if d != domain}
    for seed in SEEDS:
        folder = 'trained-boundary' if seed == 431 else f'trained-boundary-seed{seed}'
        base = features / folder / f'fold{domain}-query_dynamic_boundary'
        record = json.loads(base.with_suffix('.json').read_text(encoding='utf8'))
        path = base.with_suffix('.npz')
        rng = np.random.default_rng(seed)
        orders = [digest(rng.permutation(train).tolist()) for _ in range(8)]
        assert record['seed'] == seed and record['fold'] == domain
        assert record['arm'] == 'query_dynamic_boundary' and record['competitor_cutoff'] == 100
        assert record['train_queries'] == len(train) and record['held_queries'] == len(keys) - len(train)
        assert record['epochs'] == 8 and record['epoch_order_hashes'] == orders
        assert record['fit_keys_sha256'] == fit_key_hash
        assert record['inputs'] == manifest['row_sha256'] and record['embedding_sha256'] == training_index
        assert record['teacher'] == manifest['teacher_weight_sha256']
        assert record['model_sha256'] == file_sha(path)
        with np.load(path) as source:
            models[seed] = {name: source[name] for name in source.files}
        records[str(seed)] = record
    return models, records


def read_candidate_inputs(work, reference):
    lock = json.loads(LOCK.read_text(encoding='utf8'))
    source = {}
    for fold, identity in lock['folds'].items():
        scores = load(PUBLIC / f'native_boundary_fusion_fold{fold}_bge_scores_20261205.json.gz')
        old = load(work / f'fold{fold}' / 'crossed.json.gz')
        assert digest(scores['rows']) == scores['row_sha256']
        assert digest(old['rows']) == old['sha256'] == identity['metadata_sha256']
        assert scores['input_sha256'] == old['input_sha256'] == identity['input_sha256']
        assert scores['model_sha256'] == identity['model_sha256']
        for row, ce in zip(old['rows'], scores['rows'], strict=True):
            key = row['domain'], row['qid']
            assert key == (ce['domain'], ce['qid']) and row['docs'] == ce['docs']
            assert row['pools']['frozen'] == reference[key]['ranks']['frozen/dense']
            assert reference[key]['fold'] == int(fold)
            source[key] = (row, np.array([d['score'] for d in ce['documents']]))
    assert len(source) == len(reference) == 1211
    return source


def freeze(root, work):
    start = perf_counter()
    features = root / 'experiments/two-sided-dense-20261203'
    manifest = json.loads((features / 'manifest.json').read_text(encoding='utf8'))
    split = json.loads((PUBLIC / 'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
    assert split['sha256'] == digest(split['rows'])
    keys = [(r['domain'], r['qid']) for r in split['rows']]
    query_file = features / 'query-vectors.npy'
    assert file_sha(query_file) == manifest['feature_sha256'][query_file.name]
    query_vectors = unit(np.load(query_file))
    packet = load(RANKS)
    assert packet['sha256'] == digest(packet['rows'])
    reference = {(r['domain'], r['qid']): r for r in packet['rows']}
    assert set(keys) == set(reference)
    source = read_candidate_inputs(work, reference)
    ranks, training = [], {}
    original_head_matches = original_full_matches = 0
    projection_cost = {str(seed): 0.0 for seed in SEEDS}
    for domain in DOMAINS:
        models, training[domain] = read_checkpoints(features, domain, keys, manifest)
        path = root / 'data/track1_tempo' / domain / 'documents.jsonl'
        with path.open(encoding='utf8') as stream:
            ids = [json.loads(line)['id'] for line in stream]
        identity = manifest['corpus'][domain]
        assert digest(ids) == identity['ids_sha256']
        index = {doc: i for i, doc in enumerate(ids)}
        path = root / 'emb' / f'doc_emb_mxbai_{len(ids)}.npy'
        assert file_sha(path) == identity['vector_sha256']
        documents = np.load(path, mmap_mode='r')
        for i, key in enumerate(keys):
            if key[0] != domain:
                continue
            old, ce = source[key]
            before = reference[key]
            candidates = old['pools']['frozen']
            positions = {doc: j for j, doc in enumerate(old['docs'])}
            selected = [positions[doc] for doc in candidates]
            ce_standardized = z(ce[selected])
            vectors = unit(documents[[index[doc] for doc in old['docs']]])
            query = query_vectors[i:i + 1]
            output = {'baseline': before['ranks']['frozen/fuse_frozen']}
            for seed, weights in models.items():
                tick = perf_counter()
                cosine = (transform(query, weights, 'query') @ vectors.T)[0]
                fusion = ce_standardized + z(cosine[selected].astype(np.float64))
                ranking = [candidates[j] for j in np.argsort(-fusion, kind='stable')]
                projection_cost[str(seed)] += perf_counter() - tick
                assert sorted(ranking) == sorted(output['baseline'])
                output[str(seed)] = ranking
            old_rank = before['ranks']['frozen/fuse_dynamic']
            original_head_matches += old_rank[:10] == output['431'][:10]
            original_full_matches += old_rank == output['431']
            ranks.append(dict(domain=domain, qid=key[1], component=before['component'], ranks=output))
        print(f'Fixed candidate replay complete for {domain}', flush=True)
    assert len(ranks) == original_head_matches == 1211
    save(RANK_OUTPUT, dict(rows=ranks, sha256=digest(ranks), source_rank_sha256=packet['sha256'],
                           seed_431_replay=dict(top10=original_head_matches, top100=original_full_matches),
                           training=training, cpu_projection_rescore_rank_seconds=projection_cost,
                           wall_seconds=perf_counter() - start, new_encoder_calls=0, new_bge_calls=0))


def summarize(rows, names, field):
    domains = sorted({row['domain'] for row in rows})
    groups = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in domains]
    values = np.array([row[field] for row in rows], dtype=np.float64)
    means = np.array([values[indices].mean(axis=0) for indices in groups])
    differences = values[:, 1:] - values[:, :1]
    intervals = paired_intervals(rows, groups, np.column_stack([differences, differences.mean(axis=1)]),
                                 domains, (*names[1:], 'mean_seeds'), [r['component'] for r in rows])
    return dict(macro=dict(zip(names, means.mean(axis=0).tolist(), strict=True)),
                domain=dict(zip(domains, means.tolist(), strict=True)),
                domains_improved=dict(zip(names[1:], (means[:, 1:] > means[:, :1]).sum(axis=0).tolist(), strict=True)),
                paired=intervals)


def grade(root):
    packet = load(RANK_OUTPUT)
    data = packet['rows']
    assert digest(data) == packet['sha256']
    gold = label_bank(data, root / 'data/track1_tempo', None, 'reteco')
    inventory = load(INVENTORY)
    assert digest(inventory['rows']) == inventory['rows_sha256']
    evidence = {(r['domain'], r['qid']): [set(s) for s in r['steps']] for r in inventory['rows']}
    arms = ('baseline', *(str(seed) for seed in SEEDS))
    rows = []
    for r in data:
        key = r['domain'], r['qid']
        heads = [r['ranks'][name][:10] for name in arms]
        scores = [ndcg_at_k(head, gold[key]) for head in heads]
        row = dict(domain=r['domain'], qid=r['qid'], component=r['component'], ndcg=scores)
        if steps := evidence.get(key):
            counts = [sum(bool(set(head) & step) for step in steps) for head in heads]
            row.update(coverage=[n / len(steps) for n in counts], complete=[n == len(steps) for n in counts],
                       multiple=bool(all(steps) and not set.intersection(*steps)))
        rows.append(row)
    ndcg = summarize(rows, arms, 'ndcg')
    gains = [ndcg['macro'][name] - ndcg['macro']['baseline'] for name in arms[1:]]
    evidence_summary = {}
    for name, cohort in [('all', [r for r in rows if 'coverage' in r]),
                         ('multiple', [r for r in rows if r.get('multiple')])]:
        evidence_summary[name] = dict(queries=len(cohort), coverage=summarize(cohort, arms, 'coverage'),
                                      complete=summarize(cohort, arms, 'complete'))
    save(RESULT_OUTPUT, dict(rows=rows, arms=arms, ndcg=ndcg, coverage=evidence_summary,
                             seed_gain_minimum=min(gains), seed_gain_sample_variance=float(np.var(gains, ddof=1)),
                             rank_sha256=packet['sha256'], evidence_sha256=inventory['rows_sha256']))
    print('Domain-macro nDCG@10', ndcg['macro'], flush=True)


def check(root):
    import pytrec_eval

    ranks = load(RANK_OUTPUT)
    results = load(RESULT_OUTPUT)
    gold = label_bank(ranks['rows'], root / 'data/track1_tempo', None, 'reteco')
    assert digest(ranks['rows']) == ranks['sha256'] == results['rank_sha256']
    assert set(r['domain'] for r in ranks['rows']) == set(DOMAINS)
    labels = {str(i): {doc: 1 for doc in gold[r['domain'], r['qid']]}
              for i, r in enumerate(ranks['rows'])}
    scorer = pytrec_eval.RelevanceEvaluator(labels, {'ndcg_cut.10'})
    maximum = 0.0
    for column, name in enumerate(results['arms']):
        run = {str(i): {doc: float(100 - j) for j, doc in enumerate(r['ranks'][name])}
               for i, r in enumerate(ranks['rows'])}
        actual = scorer.evaluate(run)
        assert len(actual) == len(labels)
        for i, (reference, order) in enumerate(zip(results['rows'], ranks['rows'], strict=True)):
            assert (reference['domain'], reference['qid']) == (order['domain'], order['qid'])
            maximum = max(maximum, abs(actual[str(i)]['ndcg_cut_10'] - reference['ndcg'][column]))
    assert maximum <= 1e-12
    report = dict(queries=len(labels), variants=len(results['arms']), max_error=maximum,
                  ranks_file_sha256=file_sha(RANK_OUTPUT), results_file_sha256=file_sha(RESULT_OUTPUT))
    CHECK_OUTPUT.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'grade', 'check'))
    parser.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    parser.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/boundary-fusion-20261205'))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage == 'freeze':
            freeze(args.root, args.work)
        elif args.stage == 'grade':
            grade(args.root)
        else:
            check(args.root)
