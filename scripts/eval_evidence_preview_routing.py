"""Test whether previewing the unread suffix helps allocate a fixed rereading budget."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import isfinite, log
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.linear_model import Ridge

from coverage_cf_bound import ndcg10, read_qrels, read_steps
from lib_reteco import read_jsonl


HEAD = 4
DEPTH = 10
INCUMBENT = 1
FIT_PANELS = {'initial-186', 'confirm-155', 'reserve-109'}
HOLDOUT_PANELS = ('reserve-242', 'reserve-191')
EXTERNAL = ('multihop_news', 'musique')
ARM_FEATURE = {'gap': 0, 'head_deficit': 1, 'tail_only': 2, 'preview': 3}
LEARNED = ('learn_possible', 'learn_action')
FEATURE_NAMES = ('visible_margin_priority', 'head_deficit', 'tail_support', 'preview',
                 'largest_new_clause', 'fraction_new_clauses', 'whole_query_gain',
                 'visible_incumbent_rank', 'incumbent_whole_overlap')
WORD = re.compile(r'[a-z0-9]+')
UNITS = re.compile(r'(?<=[.!?])\s+|[;\n]+')


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def write(path, payload):
    with gzip.open(path, 'xt', encoding='utf-8', compresslevel=5) as stream:
        json.dump(payload, stream, separators=(',', ':'), allow_nan=False)


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def index(rows, fields):
    entries = {tuple(row[k] for k in fields): row for row in rows}
    if len(entries) != len(rows):
        raise ValueError(f'Duplicate input for {fields}')
    return entries


def words(text):
    return {w for w in WORD.findall(text.lower()) if len(w) >= 2 and w not in ENGLISH_STOP_WORDS}


def preview_matrix(query, excerpts):
    whole = words(query)
    clauses = [terms for clause in UNITS.split(query) if len(terms := words(clause)) >= 3]
    units = [whole, *(clauses[:8] or [whole])]
    texts = [words(text) for text in excerpts]
    weights = {w: 1 + log((len(texts) + 1) / (1 + sum(w in text for text in texts))) for w in whole}
    matrix = []
    for terms in units:
        ordered = sorted(terms)
        total = sum(weights[w] for w in ordered) or 1
        matrix.append([sum(weights[w] for w in ordered if w in text) / total for text in texts])
    return np.array(matrix).T


def features(matrix, head_scores):
    head = matrix[:HEAD, 1:].max(axis=0)
    tail = matrix[HEAD:, 1:].max(axis=0)
    new = np.maximum(tail - head, 0.)
    top, runner, _ = sorted(head_scores[1:], reverse=True)
    margin = (top - runner) / max(float(np.std(head_scores)), 1e-8)
    return [-float(margin), 1 - float(head.mean()), float(tail.mean()), float(new.mean()),
            float(new.max()), float((new > 0).mean()),
            float(matrix[HEAD:, 0].max() - matrix[:HEAD, 0].max()),
            sum(head_scores[i] > head_scores[INCUMBENT] for i in range(HEAD)) / (HEAD - 1),
            float(matrix[INCUMBENT, 0])]


def swap(items, index_a, index_b):
    out = list(items)
    out[index_a], out[index_b] = out[index_b], out[index_a]
    return out


def prepare_row(row, base, scores, metadata):
    if not (len(base) == len(set(base)) == len(scores) == len(row['excerpts']) == DEPTH
            and all(isfinite(x) for x in scores)):
        raise ValueError(f'Malformed ten-document input for {row["qid"]}')
    start = perf_counter()
    matrix = preview_matrix(row['query'], row['excerpts'])
    observed = features(matrix, scores[:HEAD])
    elapsed = perf_counter() - start
    challenger = max(range(HEAD, DEPTH), key=lambda i: scores[i])
    actor_order = swap(base, INCUMBENT, challenger) if scores[challenger] > scores[INCUMBENT] else base
    return metadata | {'qid': row['qid'], 'base': base, 'actor': actor_order, 'raw': scores,
                       'coverage': matrix.tolist(), 'features': observed, 'preview_cpu_seconds': elapsed}


def native_tokens(tokenizer, row):
    tokenizer.no_truncation()
    query_ids = tokenizer.encode(row['query'], add_special_tokens=False).ids[:192]
    query = tokenizer.decode(query_ids, skip_special_tokens=True)
    tokenizer.enable_truncation(max_length=512, strategy='only_second')
    encoded = tokenizer.encode_batch([(query, d) for d in row['excerpts']])
    return [sum(sequence.attention_mask) for sequence in encoded]


def prepare_native(args):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows, historical = [], []
    for inputs, path in zip(args.inputs, args.scores):
        source, archive = read(inputs), read(path)
        lookup = index(archive['per_query'], ('domain', 'qid'))
        if lookup.keys() != index(source['per_query'], ('domain', 'qid')).keys():
            raise ValueError('Cached native inputs and scores need identical query IDs')
        historical.append({'model': archive['model'], 'topics': len(lookup),
                           'sequences': sum(len(x['docs']) for x in lookup.values()),
                           'seconds': archive['inference_seconds']})
        for row in source['per_query']:
            score = lookup[(row['domain'], row['qid'])]
            base = row['current']
            if row['docs'] != score['docs'] or row['docs'][:DEPTH] != base or score['current'] != base:
                raise ValueError(f'Native archive order mismatch for {row["qid"]}')
            packed = row | {'excerpts': row['excerpts'][:DEPTH]}
            new = prepare_row(packed, base, score['new_scores'][:DEPTH],
                              {'group': row['domain'], 'panel': row['panel']})
            counts = native_tokens(tokenizer, packed)
            new['actor_cost'] = {'head': {'prompts': HEAD, 'prompt_tokens': sum(counts[:HEAD])},
                                 'tail': {'prompts': DEPTH-HEAD, 'prompt_tokens': sum(counts[HEAD:])}}
            rows.append(new)
    expected = {'initial-186': 186, 'confirm-155': 155, 'reserve-109': 109,
                'reserve-242': 242, 'reserve-191': 191}
    if Counter(r['panel'] for r in rows) != expected or len({r['model'] for r in historical}) != 1:
        raise ValueError('Expected all five native panels and one checkpoint')
    return {'dataset': 'reteco_train', 'start': 'maintained', 'historical_cost': historical, 'rows': rows}


def prepare_external(args):
    observed = read(args.ranks)
    bundle = read(args.bundle)['datasets'][args.dataset]['queries']
    scores = index(observed['per_query'], ('qid',))
    if observed['dataset'] != args.dataset or scores.keys() != index(bundle, ('qid',)).keys():
        raise ValueError('External scores and input bundle do not align')
    rows = []
    for row in bundle:
        old = scores[(row['qid'],)]
        if old['rankings']['base'] != row['ranking'] or old['group'] != row['group']:
            raise ValueError(f'External rank mismatch for {row["qid"]}')
        packed = row | {'excerpts': row['texts']}
        new = prepare_row(packed, row['ranking'], old['scores'], {'group': row['group']})
        new['actor_cost'] = {'head': old['cost']['single'], 'tail': old['cost']['wide']}
        rows.append(new)
    return {'dataset': args.dataset, 'start': args.start, 'hardware': observed['gpu'], 'rows': rows}


def profile_native(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    sources = [row for path in args.inputs for row in read(path)['per_query']]

    def score(question, excerpts):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        packet = tokenizer([question] * len(excerpts), excerpts, padding=True, truncation='only_second',
                           max_length=512, return_tensors='pt')
        tokens = int(packet['attention_mask'].sum())
        logits = model(**packet.to('cuda')).logits[:, 0].float().tolist()
        torch.cuda.synchronize()
        return logits, {'prompts': len(excerpts), 'forward_batches': 1, 'prompt_tokens': tokens,
                        'seconds': perf_counter() - start,
                        'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20}

    rows = []
    with torch.inference_mode():
        score('Warm up the inference kernels.', sources[0]['excerpts'][:HEAD])
        score('Warm up the inference kernels.', sources[0]['excerpts'][HEAD:DEPTH])
        for row in sources:
            query_ids = tokenizer.encode(row['query'], add_special_tokens=False, truncation=True, max_length=192)
            query = tokenizer.decode(query_ids, skip_special_tokens=True)
            head, a = score(query, row['excerpts'][:HEAD])
            tail, b = score(query, row['excerpts'][HEAD:DEPTH])
            rows.append({'group': row['domain'], 'qid': row['qid'], 'base': row['current'],
                         'raw': head + tail, 'actor_cost': {'head': a, 'tail': b}})
            if len(rows) % 50 == 0:
                print('profiled', len(rows), '/', len(sources), flush=True)
    return {'dataset': 'reteco_train', 'model': args.model.name,
            'hardware': torch.cuda.get_device_name(), 'rows': rows}


def group_by(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['group']].append(row)
    return dict(sorted(grouped.items()))


def labels_native(root, rows):
    return {(group, r['qid']): gold[r['qid']]
            for group, batch in group_by(rows).items()
            for gold in (read_qrels(root / group / 'qrels_train.txt'),) for r in batch}


def labels_external(root, dataset, rows):
    if dataset == 'multihop_news':
        q = json.loads((root / 'news-queries.json').read_text(encoding='utf-8'))
        return {(r['group'], r['qid']): {'news-' + digest(e['url'])[:24]
                for e in q[int(r['qid'])]['evidence_list']} for r in rows}
    q = {row['id']: row for row in read_jsonl(root / 'musique-dev.jsonl')}
    return {(r['group'], r['qid']): {'wiki-' + digest([p['title'], p['paragraph_text']])[:24]
            for p in q[r['qid']]['paragraphs'] if p['is_supporting']} for r in rows}


def gold_outcomes(row, labels):
    base = row['base']
    before = ndcg10(base, labels)
    actual = ndcg10(row['actor'], labels) - before
    best = max([base, *(swap(base, INCUMBENT, i) for i in range(HEAD, DEPTH))],
               key=lambda rank: ndcg10(rank, labels))
    return (ndcg10(best, labels) - before, actual), best


def priority_models(fit_rows, fit_gold, target_rows):
    fit_by_domain = group_by(fit_rows)
    for domain, batch in group_by(target_rows).items():
        training = [r for g, rows in fit_by_domain.items() if g != domain for r in rows]
        weights = np.array([1 / len(fit_by_domain[r['group']]) for r in training])
        weights /= weights.mean()
        x = np.asarray([r['features'] for r in training])
        center = np.average(x, axis=0, weights=weights)
        scale = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights)).clip(min=1e-8)
        y = np.array([gold_outcomes(r, fit_gold[(r['group'], r['qid'])])[0] for r in training])
        model = Ridge(alpha=10).fit((x - center) / scale, y, sample_weight=weights)
        predictions = model.predict((np.asarray([r['features'] for r in batch]) - center) / scale)
        for row, values in zip(batch, predictions.tolist()):
            row['priority'].update(zip(LEARNED, values))


def choose(batch, signal, quota):
    ranked = sorted(batch, key=lambda row: (-row['priority'][signal], row['tie']))
    return {row['qid'] for row in ranked[:quota]}


def plan(rows, fit, fit_gold):
    rows = [r | {'tie': digest(['preview-route-20261129', r['group'], r['qid']]),
                  'priority': {k: r['features'][i] for k, i in ARM_FEATURE.items()}} for r in rows]
    for row in rows:
        row['priority']['random'] = 0.
    arms = (*ARM_FEATURE, 'random', *LEARNED) if fit else (*ARM_FEATURE, 'random')
    if fit:
        priority_models(fit, fit_gold, rows)
    for _, batch in group_by(rows).items():
        quota = max(1, (len(batch) + 1) // 3)
        selected = {arm: choose(batch, arm, quota) for arm in arms}
        for row in batch:
            row['selected'] = {arm: row['qid'] in values for arm, values in selected.items()}
            row['random_probability'] = quota / len(batch)
            row['rankings'] = {'current': row['base'], 'always': row['actor']}
            row['rankings'].update({arm: row['actor'] if used else row['base']
                                    for arm, used in row['selected'].items()})
    return {'rows': rows, 'hash': digest([(r['group'], r['qid'], r['selected'], r['rankings']) for r in rows])}


def intervention(row, gold, steps):
    base = row['base']
    positives = [i for i in (2, 3) if base[i] in gold]
    tail = [i for i in range(HEAD, DEPTH) if base[i] not in gold]
    if base[INCUMBENT] in gold or len(positives) != 1 or not tail:
        return None
    removed = positives[0]
    displaced = tail[0]
    evidence = swap(list(range(DEPTH)), removed, displaced)
    placebo = swap(list(range(DEPTH)), 5 - removed, displaced)
    matrix = np.asarray(row['coverage'])
    logits = np.asarray(row['raw'])
    after = features(matrix[evidence], logits[evidence[:HEAD]])
    mock = features(matrix[placebo], logits[placebo[:HEAD]])
    previous = set(base[:HEAD])
    kept = {base[i] for i in evidence[:HEAD]}
    lost = sum(bool(previous & ids) and not (kept & ids) for ids in steps.values())
    return {'head_positive': base[removed], 'head_placebo': base[5-removed], 'tail_zero': base[displaced],
            'evidence_change': [a - b for a, b in zip(after, row['features'])],
            'placebo_change': [a - b for a, b in zip(mock, row['features'])], 'lost_steps': lost}


def cost_profile(rows, arm):
    costs = []
    for r in rows:
        if arm == 'current':
            continue
        read_tail = 1. if arm == 'always' else (r['random_probability'] if arm == 'random_expected'
                                                else float(r['selected'][arm]))
        costs.append((r['actor_cost']['head'], 1.))
        if read_tail:
            costs.append((r['actor_cost']['tail'], read_tail))
    n = len(rows)
    totals = {name: sum(row[name] * weight for row, weight in costs) / n
              for name in ('prompts', 'prompt_tokens')}
    totals['extra_reads'] = sum(w for _, w in costs) - (n if costs else 0)
    if costs and 'seconds' in costs[0][0]:
        seconds = sum(row['seconds'] * weight for row, weight in costs) / n
        totals.update(seconds=seconds, throughput=1 / seconds, gpu_hours_1000=seconds * 1000 / 3600,
                      batches=sum(row['forward_batches'] * w for row, w in costs) / n,
                      peak_allocated_mib=max(row['peak_allocated_mib'] for row, _ in costs),
                      input_tokens_s=totals['prompt_tokens'] / seconds)
    return totals


def bootstrap(vectors):
    means = {key: float(np.mean(values)) for key, values in vectors.items()}
    rng = np.random.default_rng(20261129)
    means_array = np.asarray(list(means.values()))
    boot = [np.asarray(v)[rng.integers(len(v), size=(5000, len(v)))].mean(axis=1)
            for v in vectors.values()]
    point = float(means_array.mean())
    worst_omission = min(float((means_array.sum() - v) / (len(means) - 1)) for v in means_array)
    return {'point': point, 'ci95': np.quantile(np.mean(boot, axis=0), [.025, .975]).tolist(),
            'minimum_group_omission': worst_omission, 'groups': means}


def nomination_audit(groups, gold):
    depths = (1, 2, 3)
    counts = Counter()
    gains = defaultdict(list)
    for group, batch in groups.items():
        quota = max(1, (len(batch) + 1) // 3)
        available = {depth: [] for depth in depths}
        for row in batch:
            rel = gold[(group, row['qid'])]
            tail = sorted(range(HEAD, DEPTH), key=lambda i: -row['raw'][i])
            for depth in depths:
                options = [ndcg10(swap(row['base'], INCUMBENT, i), rel) - row['scores']['current']
                           for i in tail[:depth]]
                best = max(0., *options)
                counts[depth] += best > 1e-12
                available[depth].append(best)
        for depth in depths:
            gains[depth].append(sum(sorted(available[depth], reverse=True)[:quota]) / len(batch))
    return {str(depth): {'queries_with_positive_swap': counts[depth],
                         'macro_gain_with_oracle_approval_and_routing': float(np.mean(gains[depth]))}
            for depth in depths}


def evaluate(frozen, gold, steps):
    groups = group_by(frozen['rows'])
    for _, batch in groups.items():
        for row in batch:
            key = row['group'], row['qid']
            rel = gold[key]
            if not rel:
                raise ValueError(f'Expected at least one judged positive for {key}')
            row['opportunity'], row['ideal_rank'] = gold_outcomes(row, rel)
            row['intervention'] = intervention(row, rel, steps.get(key, {}))
            row['available_positive'] = any(d in rel for d in row['base'][HEAD:])
            row['scores'] = {arm: ndcg10(order, rel) for arm, order in row['rankings'].items()}
            row['recall2'] = {arm: len(rel.intersection(order[:2])) / len(rel)
                              for arm, order in row['rankings'].items()}
            for values in (row['scores'], row['recall2']):
                values['random_expected'] = values['current'] + row['random_probability'] * (
                    values['always'] - values['current'])
        quota = max(1, (len(batch)+1)//3)
        for i, arm in enumerate(('swap_oracle', 'actor_oracle')):
            winners = {r['qid'] for r in sorted(batch, key=lambda r: (-r['opportunity'][i], r['tie']))[:quota]}
            for r in batch:
                gain = r['opportunity'][i] if r['qid'] in winners else 0.
                r['scores'][arm] = r['scores']['current'] + max(gain, 0.)
    rows = frozen['rows']
    score_arms = list(rows[0]['scores'])
    summaries = {metric: {arm: {g: float(np.mean([r[metric][arm] for r in batch]))
                                for g, batch in groups.items()}
                          for arm in rows[0][metric]} for metric in ('scores', 'recall2')}
    macro = {metric: {arm: float(np.mean(list(values.values()))) for arm, values in arms.items()}
             for metric, arms in summaries.items()}
    comparators = [(arm, ref) for arm in score_arms if arm not in
                   ('current', 'random_expected', 'random', 'actor_oracle', 'swap_oracle')
                   for ref in ('current', 'gap', 'random_expected') if arm != ref]
    if 'learn_action' in score_arms:
        comparators.append(('learn_action', 'learn_possible'))
    contrasts = {f'{arm}_minus_{ref}': bootstrap({g: [r['scores'][arm] - r['scores'][ref] for r in batch]
                                                for g, batch in groups.items()}) for arm, ref in comparators}
    diagnostics = [r['intervention'] for r in rows if r['intervention'] is not None]
    stats = {}
    for arm, i in ARM_FEATURE.items():
        delta = [d['evidence_change'][i] - d['placebo_change'][i] for d in diagnostics]
        stats[arm] = {'respond_more': sum(v > 1e-12 for v in delta), 'ties': sum(abs(v) <= 1e-12 for v in delta),
                      'respond_less': sum(v < -1e-12 for v in delta),
                      'mean_change': float(np.mean(delta)) if delta else None}
    summary = {'queries': len(rows), 'counts': {g: len(batch) for g, batch in groups.items()},
               'macro': macro, 'groups': summaries, 'contrasts': contrasts,
               'changed': {arm: sum(r['rankings'][arm] != r['base'] for r in rows) for arm in rows[0]['rankings']},
               'swap_potential': sum(r['opportunity'][0] > 1e-12 for r in rows),
               'actor_helps': sum(r['opportunity'][1] > 1e-12 for r in rows),
               'actor_harms': sum(r['opportunity'][1] < -1e-12 for r in rows),
               'nomination': nomination_audit(groups, gold),
               'diagnostic': {'cases': len(diagnostics), 'with_lost_steps': sum(d['lost_steps'] > 0 for d in diagnostics),
                              'by_signal': stats},
               'rank_hash': frozen['hash'],
               'cost': {arm: cost_profile(rows, arm) for arm in score_arms if not arm.endswith('_oracle')},
               'preview_cpu_seconds_per_query': float(np.mean([r['preview_cpu_seconds'] for r in rows]))}
    for r in rows:
        del r['coverage'], r['base'], r['actor'], r['tie']
    summary['per_query'] = rows
    return summary


def run(args):
    frozen = read(args.prepared)
    rows = frozen.pop('rows')
    index(rows, ('group', 'qid'))
    if frozen['dataset'] == 'reteco_train':
        train = [r for r in rows if r['panel'] in FIT_PANELS]
        if args.profile:
            profile = read(args.profile)
            measured = index(profile['rows'], ('group', 'qid'))
            expected = index([r for r in rows if r['panel'] in HOLDOUT_PANELS], ('group', 'qid'))
            if measured.keys() != expected.keys() or profile['model'] != frozen['historical_cost'][0]['model']:
                raise ValueError('Profile uses a different population or checkpoint')
            drift = 0.
            for k, stored in expected.items():
                observed = measured[k]
                if observed['base'] != stored['base'] or any(
                        observed['actor_cost'][s]['prompts'] != stored['actor_cost'][s]['prompts']
                        or not 0 < observed['actor_cost'][s]['prompt_tokens'] <= 512 * stored['actor_cost'][s]['prompts']
                        for s in ('head', 'tail')):
                    raise ValueError(f'Profile input mismatch for {k}')
                drift = max(drift, max(abs(a-b) for a, b in zip(observed['raw'], stored['raw'])))
                stored['actor_cost'] = observed['actor_cost']
            frozen['hardware'] = profile['hardware']
            frozen['profile_max_logit_drift'] = drift
        frozen['token_count_source'] = 'measured_attention_mask' if args.profile else 'tokenizer_file_replay'
        known = labels_native(args.data, train)
        plans = {panel: plan([r for r in rows if r['panel'] == panel], train, known)
                 for panel in HOLDOUT_PANELS}
        for label, ranking in plans.items():
            print(label, 'frozen rank digest', ranking['hash'], flush=True)
        outputs = {}
        for label, ranking in plans.items():
            targets = ranking['rows']
            annotations = {(d, r['qid']): by_step.get(r['qid'], {})
                           for d, group in group_by(targets).items()
                           for by_step in (read_steps(args.data / d / 'qrels_steps_train.txt'),) for r in group}
            outputs[label] = evaluate(ranking, labels_native(args.data, targets), annotations)
    else:
        if args.profile:
            raise ValueError('External scoring already includes measured costs')
        ranking = plan(rows, [], {})
        print(frozen['start'], 'frozen rank digest', ranking['hash'], flush=True)
        outputs = {'evaluation': evaluate(ranking, labels_external(args.data, frozen['dataset'], rows), {})}
    for label, report in outputs.items():
        print(label, 'queries', report['queries'], 'nDCG', report['macro']['scores'], flush=True)
    return frozen | {'feature_names': FEATURE_NAMES, 'reports': outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    native = commands.add_parser('prepare-native')
    native.add_argument('--inputs', type=Path, nargs=3, required=True)
    native.add_argument('--scores', type=Path, nargs=3, required=True)
    native.add_argument('--tokenizer', type=Path, required=True)
    profile = commands.add_parser('profile-native')
    profile.add_argument('--inputs', type=Path, nargs=2, required=True)
    profile.add_argument('--model', type=Path, required=True)
    external = commands.add_parser('prepare-external')
    external.add_argument('--dataset', choices=EXTERNAL, required=True)
    external.add_argument('--start', choices=('bm25', 'frozen'), required=True)
    external.add_argument('--bundle', type=Path, required=True)
    external.add_argument('--ranks', type=Path, required=True)
    evaluate_stage = commands.add_parser('evaluate')
    evaluate_stage.add_argument('--prepared', type=Path, required=True)
    evaluate_stage.add_argument('--data', type=Path, required=True)
    evaluate_stage.add_argument('--profile', type=Path)
    for stage in (native, profile, external, evaluate_stage):
        stage.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    action = {'prepare-native': prepare_native, 'profile-native': profile_native,
              'prepare-external': prepare_external, 'evaluate': run}
    write(args.output, action[args.command](args))


if __name__ == '__main__':
    main()
