"""Fit matched document rankers over frozen and position-shuffled window scores."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from eval_conditional_score_fusion import BRIGHT_COLLECTIONS, allocate, checked, judgments
from evaluate_bright_full_pipeline import components
from ir_metrics import ndcg_at_k
from native_fixed_budget_nomination import z
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC
from study_same_year_localization import ROOT, read_json, sha, write_json


DATASETS = ('native', 'bright', 'multihop_news')
MODES = ('zero', 'tuned')
FITS = ('base_fit', 'distribution', 'ordered', 'permutation')
ARMS = ('equal_z', 'two_ce', *FITS)
PREFIX = 'ordered_window_evidence_20261210'


def artifact(dataset, kind):
    return PUBLIC / f'{dataset}_{PREFIX}_{kind}.json.gz'


def archives(root, dataset):
    if dataset == 'native':
        split = read_json(PUBLIC / 'native_crossfit_assignment_20261203.json')
        assert split['sha256'] == digest(split['rows'])
        lookup = {(r['domain'], r['qid']): (r['fold'], r['component']) for r in split['rows']}
        for fold in range(3):
            stem = f'native_crossfit_fold{fold}'
            ref = checked(PUBLIC / f'{stem}_rankings_20261203.json.gz', 'sha256')
            fit_dir = root / f'experiments/native-crossfit-20261203/fold{fold}'
            retrieval = checked(fit_dir / 'held-retrieval.json.gz', 'sha256')
            banks = {m: checked(PUBLIC / f'{stem}_{m}_scores_20261203.json.gz', 'row_sha256') for m in MODES}
            assert ref['raw_retrieval_sha256'] == retrieval['sha256']
            assert ref['score_hashes'] == {m: banks[m]['row_sha256'] for m in MODES}
            yield ref, retrieval, banks, lookup, fold
    elif dataset == 'bright':
        folder = root / 'experiments/bright-full-pipeline-20261202'
        for domain in BRIGHT_COLLECTIONS:
            stem = f'bright_full_pipeline_{domain}'
            ref = checked(PUBLIC / f'{stem}_rankings_20261202.json.gz', 'sha256')
            retrieval = checked(folder / domain / 'retrieval.json.gz', 'sha256')
            banks = {m: checked(PUBLIC / f'{stem}_{m}_scores_20261202.json.gz', 'row_sha256') for m in MODES}
            assert ref['retrieval_sha256'] == retrieval['sha256']
            assert ref['score_sha256'] == {m: banks[m]['row_sha256'] for m in MODES}
            yield ref, retrieval, banks, {}, domain
    else:
        ref = checked(PUBLIC / 'boundary_replication_multihop_news_rankings_20261203.json.gz', 'sha256')
        retrieval = checked(PUBLIC / 'probe_bge_confirmation_multihop_news_retrieval_20261202.json.gz', 'sha256')
        tuned = root / 'experiments/probe-bge-confirmation-20261202/multihop_news/ce.private.json.gz'
        banks = {'zero': checked(PUBLIC / 'boundary_replication_multihop_news_zero_scores_20261203.json.gz', 'row_sha256'),
                 'tuned': checked(tuned, 'row_sha256')}
        assert all(ref[f'{m}_scores_sha256'] == banks[m]['row_sha256'] for m in MODES)
        yield ref, retrieval, banks, {}, dataset


def ordered_features(scores):
    highest = float(scores.max())
    i = int(scores.argmax())
    adjacent = max(scores[max(0, i-1):i].tolist()+scores[i+1:i+2].tolist(), default=highest)
    apart = max(scores[:max(0, i-1)].tolist()+scores[i+2:].tolist(), default=highest)
    near_pair = np.minimum(scores[1:], scores[:-1]).max() if len(scores) >= 2 else highest
    separate_pair = np.minimum(np.maximum.accumulate(scores)[:-2], scores[2:]).max() if len(scores) >= 3 else highest
    return near_pair, separate_pair, adjacent, apart


def features(dense, documents, key):
    maximum = np.array([d['score'] for d in documents], dtype=float)
    top_z = z(maximum)
    dense_z = z(np.asarray(dense, dtype=float))
    baseline = dense_z + top_z
    full, shuffled = [], []
    center, scale = maximum.mean(), max(float(maximum.std()), 1e-12)
    for j, d in enumerate(documents):
        raw = np.asarray(d['window_scores'], dtype=float)
        assert len(raw) == d['model_inputs'] and maximum[j] == raw.max()
        scores = (raw - center) / scale
        max_gap = scores.max() - np.partition(scores, -2)[-2] if len(scores) > 1 else 0.
        head = (dense_z[j], top_z[j], np.log(len(scores)), max_gap,
                scores.mean(), scores.std(), np.median(scores))
        seed = int(digest([PREFIX, *key, j])[:16], 16)
        permuted = np.random.default_rng(seed).permutation(scores) if len(scores) > 1 else scores
        full.append((*head, *ordered_features(scores)))
        shuffled.append((*head, *ordered_features(permuted)))
    return np.array(full), np.array(shuffled), baseline, dense_z + 2 * top_z


def build(root, dataset):
    records, banks_by_arm = [], {m: [] for m in MODES}
    sources = {}
    for ref, retrieval, banks, lookup, shard in archives(root, dataset):
        assert banks['zero']['recipe'] == banks['tuned']['recipe']
        assert banks['zero']['recipe']['window'] == 250 and banks['zero']['recipe']['stride'] == 192
        sources[str(shard)] = dict(reference=ref['sha256'], retrieval=retrieval['sha256'],
            score_hashes={m: banks[m]['row_sha256'] for m in MODES}, checkpoints={m: banks[m]['model_sha256'] for m in MODES})
        for row, before, a, b in zip(retrieval['rows'], ref['rows'], *(banks[m]['rows'] for m in MODES), strict=True):
            assert (row['domain'], row['qid']) == (before['domain'], before['qid']) == (a['domain'], a['qid']) == (b['domain'], b['qid'])
            assert row['docs'] == a['docs'] == b['docs']
            assert all(x['window_input_lengths'] == y['window_input_lengths']
                       for x, y in zip(a['documents'], b['documents'], strict=True))
            if dataset == 'native':
                assert lookup[row['domain'], row['qid']][0] == shard
                candidates, signals = row['docs'], row['dense']
                archived = {m: before['ranks'][m+'/fusion'] for m in MODES}
            elif dataset == 'bright':
                candidates, signals = row['pools']['frozen'], row['dense']['frozen']
                archived = {m: before['ranks'][f'frozen/{m}_fusion'] for m in MODES}
            else:
                candidates, signals = row['pools']['original'], row['dense']
                archived = {m: before['ranks'][m] for m in MODES}
            index = {d: i for i, d in enumerate(row['docs'])}
            selected = [index[doc] for doc in candidates]
            assert len(selected) == len(set(selected)) == 100
            key = row['domain'], row['qid']
            record = dict(domain=key[0], qid=key[1], docs=candidates, component=lookup.get(key, (None, None))[1], base={})
            for mode, bank in zip(MODES, (a, b), strict=True):
                docs = [bank['documents'][i] for i in selected]
                x, x_perm, base_score, two_ce = features([signals[i] for i in selected], docs, (dataset, *key))
                assert [candidates[i] for i in np.argsort(-base_score, kind='stable')] == archived[mode]
                banks_by_arm[mode].append((x, x_perm, base_score, two_ce))
                record['base'][mode] = dict(disjoint=sum(d['model_inputs'] >= 3 for d in docs), windows=sum(d['model_inputs'] for d in docs))
            records.append(record)
        print(dataset, shard, 'replayed', flush=True)
    assert len(records) == dict(native=1211, bright=1384, multihop_news=42)[dataset]
    return records, {m: tuple(np.stack(col) for col in zip(*bank)) for m, bank in banks_by_arm.items()}, sources


def weight_rows(records, labels):
    count = {d: sum(r['domain'] == d for r in records) for d in {r['domain'] for r in records}}
    weights = np.empty_like(labels, dtype=float)
    for i, r in enumerate(records):
        y = labels[i]
        classes = sum(bool(np.any(y == kind)) for kind in (0, 1))
        for kind in (0, 1):
            selection = y == kind
            n = int(selection.sum())
            if n:
                weights[i, selection] = 1 / (count[r['domain']] * classes * n)
    return weights / weights.mean()


def fit(records, features, gold, keep):
    from sklearn.linear_model import LogisticRegression

    sample = [records[i] for i in keep]
    labels = np.array([[d in gold[r['domain'], r['qid']] for d in r['docs']] for r in sample], dtype=int)
    weights = weight_rows(sample, labels).ravel()
    fitted = {}
    for name, matrix, width in zip(FITS, (features[0], features[0], features[0], features[1]), (3, 7, 11, 11), strict=True):
        x = matrix[keep, :, :width].reshape(-1, width)
        mean = np.average(x, axis=0, weights=weights)
        deviation = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=weights)), 1e-9)
        model = LogisticRegression(C=1., max_iter=500)
        model.fit((x-mean)/deviation, labels.ravel(), sample_weight=weights)
        assert model.n_iter_[0] < model.max_iter
        fitted[name] = dict(weights=(model.coef_[0]/deviation).tolist(), intercept=float(model.intercept_[0]-(mean/deviation) @ model.coef_[0]),
                            fit_mean=mean.tolist(), fit_scale=deviation.tolist())
    return fitted


def predict(records, bank, fitted, indices, output):
    for mode, (real, shuffled, baseline, two_ce) in bank.items():
        for i in indices:
            row = records[i]
            scores = dict(equal_z=baseline[i], two_ce=two_ce[i])
            for name, parameters in fitted.items():
                coeff = np.array(parameters['weights'])
                x = shuffled[i] if name == 'permutation' else real[i]
                estimate = x[:, :len(coeff)] @ coeff + parameters['intercept']
                scores[name] = z(baseline[i]) + z(estimate)
            output[i][mode] = {name: [row['docs'][j] for j in np.argsort(-s, kind='stable')[:10]] for name, s in scores.items()}


def train_and_freeze(root):
    start = perf_counter()
    native, native_bank, sources = build(root, 'native')
    gold = label_bank(native, root / 'data/track1_tempo', None, 'reteco')
    assert all(gold[r['domain'], r['qid']] for r in native)
    elapsed = 0.
    prediction_time = 0.
    held_source = {}
    predictions = [{} for _ in native]
    for domain in sorted({r['domain'] for r in native}):
        held = [i for i, r in enumerate(native) if r['domain'] == domain]
        excluded = {native[i]['component'] for i in held}
        fit_rows = [i for i, r in enumerate(native) if r['domain'] != domain and r['component'] not in excluded]
        t = perf_counter()
        model = fit(native, native_bank['zero'], gold, fit_rows)
        elapsed += perf_counter()-t
        t = perf_counter()
        predict(native, native_bank, model, held, predictions)
        prediction_time += perf_counter()-t
        held_source[domain] = dict(fit_queries=len(fit_rows), projected_queries=len(held), coefficients=model,
                                   fit_key_hash=digest([(native[i]['domain'], native[i]['qid']) for i in fit_rows]))
    all_rows = list(range(len(native)))
    t = perf_counter()
    export = fit(native, native_bank['zero'], gold, all_rows)
    elapsed += perf_counter()-t
    freeze('native', native, predictions, sources, held_source, start, elapsed, prediction_time)
    for dataset in DATASETS[1:]:
        t = perf_counter()
        rows, bank, external = build(root, dataset)
        preds = [{} for _ in rows]
        p = perf_counter()
        predict(rows, bank, export, range(len(rows)), preds)
        freeze(dataset, rows, preds, external, dict(native_fit=export, native_fit_queries=len(all_rows)), t, 0., perf_counter()-p)


def freeze(dataset, rows, predictions, sources, training, start, elapsed, prediction_time):
    checks = []
    for row, pred in zip(rows, predictions, strict=True):
        assert set(pred) == set(MODES)
        checks.append(dict(**{k: row[k] for k in ('domain', 'qid', 'component', 'base')}, ranks=pred))
    write_json(artifact(dataset, 'ranks'), dict(rows=checks, sha256=digest(checks), cost=dict(added_model_calls=0,
        added_tokens=0, fit_seconds=elapsed, prediction_seconds=prediction_time,
        processing_seconds=perf_counter()-start), sources=sources, fit=training))
    print(dataset, 'frozen', len(checks), 'fit seconds', elapsed, flush=True)


def grade(root, dataset):
    packet = read_json(artifact(dataset, 'ranks'))
    assert digest(packet['rows']) == packet['sha256']
    gold, metadata, _ = judgments(root, dataset, packet['rows'])
    rows = []
    for r in packet['rows']:
        key = r['domain'], r['qid']
        positives = gold[key]
        meta = metadata.get(key, {})
        row = dict(**r, positive_ids=sorted(positives), corpus_sha256=meta.get('corpus_sha256', key[0]),
                   overlap=bool(meta.get('native_exact_overlap') or meta.get('lexical_source_overlap')),
                   scores={m: [ndcg_at_k(r['ranks'][m][a], positives) for a in ARMS] for m in MODES})
        row['membership_order'] = {}
        for mode in MODES:
            for control in ('equal_z', 'permutation'):
                plans = r['ranks'][mode]
                split = allocate(plans[control], plans['ordered'], positives)
                a, b = (row['scores'][mode][ARMS.index(k)] for k in ('ordered', control))
                assert abs(sum(split)-(a-b)) < 1e-12
                row['membership_order'][f'{mode}/{control}'] = split
        row.pop('ranks')
        rows.append(row)
    cohorts = {'all': rows, 'disjoint_available': [r for r in rows if r['base']['tuned']['disjoint']]}
    if dataset == 'bright':
        cohorts['without_native_query_overlap'] = [r for r in rows if not r['overlap']]
        assert len(cohorts['without_native_query_overlap']) == 1377
    out = {}
    for name, selected in cohorts.items():
        groups = sorted({r['domain'] for r in selected})
        strata = [np.array([i for i, r in enumerate(selected) if r['domain'] == d]) for d in groups]
        macro, effects, domain_means = {}, {}, {}
        cluster = [r['component'] for r in selected] if dataset == 'native' else components(selected)
        for mode in MODES:
            values = np.array([r['scores'][mode] for r in selected])
            per_domain = [values[idx].mean(0) for idx in strata]
            means = np.mean(per_domain, axis=0)
            macro[mode] = dict(zip(ARMS, means.tolist(), strict=True))
            domain_means[mode] = {d: dict(zip(ARMS, v.tolist(), strict=True)) for d, v in zip(groups, per_domain, strict=True)}
            ordered = values[:, ARMS.index('ordered')]
            change = {a: ordered - values[:, ARMS.index(a)] for a in ('equal_z', 'two_ce', 'distribution', 'permutation')}
            effects[mode] = paired_intervals(selected, strata, np.column_stack(list(change.values())), groups,
                                              tuple(change), cluster)
        parts = {k: np.mean([np.mean([selected[i]['membership_order'][k] for i in idx], axis=0)
                             for idx in strata], axis=0).tolist() for k in selected[0]['membership_order']}
        out[name] = dict(queries=len(selected), macro=macro, domains=domain_means, paired=effects, membership_order=parts)
    write_json(artifact(dataset, 'results'), dict(rows=rows, groups=out, scores_sha256=packet['sha256'], policy_order=ARMS))
    print(dataset, out['all']['macro'], flush=True)


def verify(dataset):
    import pytrec_eval

    packet = read_json(artifact(dataset, 'ranks'))
    results = read_json(artifact(dataset, 'results'))
    rows = results['rows']
    assert digest(packet['rows']) == packet['sha256'] == results['scores_sha256']
    assert [(r['domain'], r['qid']) for r in rows] == [(r['domain'], r['qid']) for r in packet['rows']]
    qrels = {str(i): {d: 1 for d in r['positive_ids']} for i, r in enumerate(rows)}
    scorer = pytrec_eval.RelevanceEvaluator(qrels, {'ndcg_cut.10'})
    maximum = 0.
    for m in MODES:
        for column, arm in enumerate(ARMS):
            run = {str(i): {doc: float(10-j) for j, doc in enumerate(r['ranks'][m][arm])} for i, r in enumerate(packet['rows'])}
            actual = scorer.evaluate(run)
            assert set(actual) == set(qrels)
            maximum = max(maximum, max(abs(actual[str(i)]['ndcg_cut_10']-r['scores'][m][column]) for i, r in enumerate(rows)))
    assert maximum < 1e-12
    write_json(artifact(dataset, 'replay'), dict(queries=len(rows), comparisons=len(rows)*len(MODES)*len(ARMS),
               max_error=maximum, rank_sha256=packet['sha256'], result_file_sha256=sha(artifact(dataset, 'results'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'grade', 'verify'))
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage == 'fit':
            train_and_freeze(args.root)
        else:
            if args.dataset is None:
                parser.error('--dataset is required for grade or verify')
            if args.stage == 'verify':
                verify(args.dataset)
            else:
                grade(args.root, args.dataset)
