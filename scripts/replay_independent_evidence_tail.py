"""Score isolated query requirements and replay fixed rank-ten exchanges."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from coverage_cf_bound import ndcg10, read_steps
from eval_contrastive_evidence_retrieval import identify_fragments
from lib_reteco import load_qrels


SIZES = (450, 242, 191)
LEARNED = ('whole', 'focal', 'head_maximum', 'head_calibrated')
ARMS = ('current', 'raw_whole', *LEARNED)
FOCAL = ("Judge only the focal request in the query. Accept a document if it "
         "provides evidence that can directly help answer that request under "
         "its stated constraints. Related subject matter alone is insufficient.")


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == '.gz':
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump(value, stream, separators=(',', ':'), allow_nan=False)
    else:
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':')).encode()).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def key(row):
    return row['domain'], row['qid']


def prepare(root, reserve_offers=None):
    sources = {}
    rows = []
    reserve = {}
    if reserve_offers:
        sources['191_offers'] = file_digest(reserve_offers)
        offers = read(reserve_offers)['per_query']
        reserve = {key(row): row for row in offers}
        if len(reserve) != 191 or len(offers) != 191:
            raise ValueError('Expected the archived offers on 191 unique queries')
    for size in SIZES:
        path = root / f'fifth-ranker-{size}-inputs-20261127.json.gz'
        sources[size] = file_digest(path)
        batch = read(path)['per_query']
        if len(batch) != size:
            raise ValueError(f'Unexpected sample size in {path}')
        for row in batch:
            if size == 191 and reserve:
                offer = reserve[key(row)]
                if (row['current'] != offer['current'] or row['query'] != offer['query'] or
                        row['docs'] != row['current'] or not offer['docs'] or
                        offer['docs'][0] != row['current'][9] or row['excerpts'][9] != offer['excerpts'][0] or
                        abs(row['prior_score']-offer['prior_score']) > 1e-12 or
                        len(offer['sources']) != 3 or any(len(s) != 4 for s in offer['sources'])):
                    raise ValueError(f'Reserve offers disagree with the fixed start on {key(row)}')
                row = row | {'docs': row['docs']+offer['docs'][1:],
                             'excerpts': row['excerpts']+offer['excerpts'][1:],
                             'sources': [row['current'], *offer['sources']]}
            docs, current, excerpts = row['docs'], row['current'], row['excerpts']
            if (len(current) != 10 or docs[:10] != current or
                    len(set(docs)) != len(docs) or len(excerpts) != len(docs)):
                raise ValueError(f'Unexpected candidate layout for {key(row)}')
            questions = identify_fragments(row['query'])
            focus = [f'Focal request: {questions[0]}'] if questions else [
                'Focal request: ' + row['query']]
            if len(questions) > 1:
                followup = questions[-1].removeprefix(questions[0] + ' ')
                focus.append(f'Focal request: {followup}\nQuestion context: {questions[0]}')
            rows.append(row | {'size': size, 'views': [row['query'], *focus]})
    if len(rows) != len({key(row) for row in rows}):
        raise ValueError('The archived panels must be disjoint')
    return rows, sources


def infer(rows, checkpoint, batch_size, max_len):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_qwen3_rerank import INSTRUCT, PREFIX, SUFFIX

    model_started = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float16, device_map='cuda', attn_implementation='sdpa',
        local_files_only=True).eval()
    yes = tok.convert_tokens_to_ids('yes')
    no = tok.convert_tokens_to_ids('no')
    prefix = tok.encode(PREFIX, add_special_tokens=False)
    suffix = tok.encode(SUFFIX, add_special_tokens=False)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - model_started
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    prompts, places = [], []
    scores = []
    usage = defaultdict(Counter)
    for i, row in enumerate(rows):
        viewed = len(row['docs']) > 10
        scores.append([[None]*len(row['docs']) for _ in row['views']] if viewed else [])
        counts = usage[row['size']]
        counts.update(questions=1, active=int(viewed))
        if not viewed:
            continue
        for j, query in enumerate(row['views']):
            for k, doc in enumerate(row['excerpts']):
                instruction = INSTRUCT if j == 0 and not row.get('focus_only') else FOCAL
                prompts.append(f'<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}')
                places.append((i, j, k))
    tokens = tok(prompts, add_special_tokens=False, return_attention_mask=False,
                 verbose=False)['input_ids']
    lengths = [len(t) for t in tokens]
    body_cap = max_len-len(prefix)-len(suffix)
    for i, ids in enumerate(tokens):
        row, view, _ = places[i]
        counts = usage[rows[row]['size']]
        if len(ids) > body_cap:
            counts['truncated'] += 1
        tokens[i] = prefix + ids[:body_cap] + suffix
        counts.update(inputs=1, tokens=len(tokens[i]),
                      whole_inputs=int(view == 0 and not rows[row].get('focus_only')))
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    forward_start = time.perf_counter()
    gpu_batches = 0
    cache_limit = min(3 * 1024**3, int(torch.cuda.get_device_properties(0).total_memory*.4))
    with torch.inference_mode():
        for step in range(0, len(order), batch_size):
            indices = order[step:step+batch_size]
            batch = tok.pad({'input_ids': [tokens[i] for i in indices]}, return_tensors='pt')
            logits = model(input_ids=batch['input_ids'].to('cuda'),
                           attention_mask=batch['attention_mask'].to('cuda'),
                           logits_to_keep=1, use_cache=False).logits[:, -1].float()
            for i, margin in zip(indices, (logits[:, yes]-logits[:, no]).cpu().tolist(), strict=True):
                r, v, d = places[i]
                scores[r][v][d] = margin
            del logits
            # Length-sorted batches use many shapes. Release inactive
            # allocations before WDDM starts paging shared GPU memory.
            if torch.cuda.memory_reserved() > cache_limit:
                torch.cuda.empty_cache()
            gpu_batches += 1
            if gpu_batches == 1 or gpu_batches % 40 == 0:
                print(f'{min(len(order), step+batch_size)}/{len(order)} prompts '
                      f'({time.perf_counter()-forward_start:.1f}s GPU stage, '
                      f'{torch.cuda.memory_reserved()/1024**2:.0f} MiB reserved)', flush=True)
    torch.cuda.synchronize()
    forward_seconds = time.perf_counter() - forward_start
    seconds = time.perf_counter() - start
    questions, calls = len(rows), len(order)
    report = {
        'questions': questions, 'active': sum(c['active'] for c in usage.values()),
        'by_panel': dict(usage), 'model_inputs': calls, 'gpu_batches': gpu_batches,
        'prompt_tokens': sum(c['tokens'] for c in usage.values()), 'generated_tokens': 0,
        'truncated_inputs': sum(c['truncated'] for c in usage.values()),
        'prompt_untruncated_p95': float(np.percentile(lengths, 95))+len(prefix)+len(suffix),
        'model_load_seconds': load_seconds, 'forward_seconds': forward_seconds,
        'scoring_seconds': seconds, 'amortized_seconds_per_question': seconds/questions,
        'questions_per_second': questions/seconds, 'inputs_per_second': calls/seconds,
        'gpu_hours_per_1000_questions': forward_seconds*1000/questions/3600,
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mib': torch.cuda.max_memory_reserved()/1024**2,
        'gpu': torch.cuda.get_device_name(), 'batch_size': batch_size, 'input_cap': max_len,
    }
    return scores, report


def score_rows(rows, args):
    scores, cost = infer(rows, args.checkpoint, args.batch, args.max_len)
    result = []
    for row, margins in zip(rows, scores, strict=True):
        fields = {k: row[k] for k in ('domain', 'qid', 'panel', 'size', 'current',
                                     'docs', 'sources', 'prior_score')}
        result.append(fields | {'margins': margins})
    return result, cost


def combined_cost(first, second):
    first_panels = {str(k): v for k, v in first['by_panel'].items() if str(k) != '191'}
    second_panels = {str(k): v for k, v in second['by_panel'].items()}
    if set(first_panels) != {'450', '242'} or set(second_panels) != {'191'}:
        raise ValueError('Only the 191-question score pass may supplement the first two panels')
    questions = sum(v['questions'] for v in (first_panels | second_panels).values())
    cost = {k: first[k]+second[k] for k in ('model_inputs', 'gpu_batches', 'prompt_tokens',
                                           'generated_tokens', 'truncated_inputs', 'model_load_seconds',
                                           'forward_seconds', 'scoring_seconds', 'active')}
    cost.update({k: max(first[k], second[k]) for k in ('peak_allocated_mib', 'peak_reserved_mib')})
    cost.update(questions=questions, by_panel=first_panels | second_panels,
                amortized_seconds_per_question=cost['scoring_seconds']/questions,
                questions_per_second=questions/cost['scoring_seconds'],
                inputs_per_second=cost['model_inputs']/cost['scoring_seconds'],
                gpu_hours_per_1000_questions=cost['forward_seconds']*1000/questions/3600,
                gpu=first['gpu'], batch_size=first['batch_size'], input_cap=first['input_cap'])
    return cost


def score(args):
    base, _ = prepare(args.archive_dir)
    if args.pilot_only:
        if args.reserve_offers or args.base_scores:
            raise ValueError('The pilot scores the first two panels only')
        result, cost = score_rows(base, args)
        rows, sources = prepare(args.archive_dir)
        segments = {'first_two_panels': cost}
    else:
        if not args.reserve_offers or not args.base_scores:
            raise ValueError('Provide the archived reserve offers and frozen first two panel scores')
        rows, sources = prepare(args.archive_dir, args.reserve_offers)
        previous = read(args.base_scores)
        if (previous['input_sha256'] != digest(base) or previous['checkpoint'] != args.checkpoint.name or
                previous['cost']['batch_size'] != args.batch or previous['cost']['input_cap'] != args.max_len):
            raise ValueError('The retained score bank differs from the frozen pilot inputs or configuration')
        reserve = [r for r in rows if r['size'] == 191]
        if any(len(r['docs']) <= 10 for r in reserve):
            raise ValueError('Every supplemented reserve query must have an outside candidate')
        reserve_scores, reserve_cost = score_rows(reserve, args)
        result = [r for r in previous['rows'] if r['size'] != 191] + reserve_scores
        cost = combined_cost(previous['cost'], reserve_cost)
        segments = {'first_two_panels': previous['cost'], 'reserve': reserve_cost}
    if [key(r) for r in result] != [key(r) for r in rows]:
        raise ValueError('The merged score bank does not match the fixed archive order')
    write(args.output, {'sources_sha256': sources, 'input_sha256': digest(rows),
                        'checkpoint': args.checkpoint.name, 'cost': cost,
                        'scoring_segments': segments, 'rows': result})
    print(json.dumps(cost, indent=2), flush=True)


def qrels(data, rows):
    pools = {domain: load_qrels(data/domain, 'train')
             for domain in {row['domain'] for row in rows}}
    return {key(row): {d for d, rel in pools[row['domain']].get(row['qid'], {}).items()
                       if rel > 0} for row in rows}


def head_reference(rows, gold):
    """Reference distribution of maxima for heads with no judged positive."""
    maxima = [value for row in rows
              if gold[key(row)].isdisjoint(row['current'][:9])
              for value in np.max(np.asarray(row['margins'])[1:, :9], axis=1)]
    if not maxima:
        raise ValueError('No fitting queries for the head reference')
    return np.sort(maxima)


def features(row, reference, arm):
    from scipy.special import expit

    matrix = np.asarray(row['margins'])
    whole, raw_focal = matrix[0], matrix[1:]
    votes = Counter(d for source in row['sources'] for d in source)
    counts = np.array([votes[d] for d in row['docs']])
    common = [whole[10:] - whole[9], counts[10:] - counts[9]]
    if arm == 'whole':
        return np.column_stack(common)
    focal = expit(raw_focal)
    difference = focal[:, 10:] - focal[:, 9:10]
    if arm == 'head_maximum':
        retained = np.max(focal[:, :9], axis=1, keepdims=True)
        difference = np.maximum(focal[:, 10:], retained) - np.maximum(focal[:, 9:10], retained)
    if arm == 'head_calibrated':
        retained = np.max(raw_focal[:, :9], axis=1, keepdims=True)
        percentile = np.searchsorted(reference, retained, side='right') / len(reference)
        room = 1 - np.clip((percentile-.9)/.1, 0, 1)
        difference = difference * room
    return np.column_stack([*common, difference.mean(axis=0)])


def fit(rows, gold, reference, arm, domain_sizes):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    # The unit being predicted is the actual additive contribution at rank ten.
    targets = []
    weights = []
    for row in rows:
        positive = gold[key(row)]
        incumbent = row['current'][9]
        targets.extend(ndcg10(row['current'][:9]+[d], positive)-row['prior_score']
                       for d in row['docs'][10:])
        weight = 1/(domain_sizes[row['domain']] * (len(row['docs'])-10))
        weights.extend([weight] * (len(row['docs'])-10))
        if abs(ndcg10(row['current'], positive)-row['prior_score']) > 1e-12:
            raise ValueError(f'Archived score differs for {key(row)} with incumbent {incumbent}')
    weights = np.asarray(weights) / np.mean(weights)
    values = np.vstack([features(row, reference, arm) for row in rows])
    scale = StandardScaler().fit(values, sample_weight=weights)
    estimator = Ridge(alpha=10).fit(scale.transform(values), targets, sample_weight=weights)
    return scale, estimator


def replacement(offers, utility, incumbent):
    best = int(np.argmax(utility))
    return offers[best] if utility[best] > 1e-12 else incumbent


def rank(args):
    cache = read(args.scores)
    rows = cache['rows']
    if any(not any(r['size'] == size and r['margins'] for r in rows) for size in SIZES):
        raise ValueError('An assessment panel has no scored outside candidates')
    discovery = [r for r in rows if r['size'] == 450 and r['margins']]
    domain_sizes = Counter(r['domain'] for r in rows if r['size'] == 450)
    gold = qrels(args.data, discovery)
    strategy = {}
    fit_started = time.perf_counter()
    for domain in sorted({r['domain'] for r in rows}):
        fitting = [r for r in discovery if r['domain'] != domain]
        reference = head_reference(fitting, gold)
        strategy[domain] = (reference, {arm: fit(fitting, gold, reference, arm, domain_sizes)
                                        for arm in LEARNED})
    fit_seconds = time.perf_counter() - fit_started
    decisions_started = time.perf_counter()
    ranks = []
    for row in rows:
        incumbent = row['current'][9]
        offers = row['docs'][10:]
        last = dict.fromkeys(ARMS, incumbent)
        audits = {}
        if offers:
            reference, estimators = strategy[row['domain']]
            whole = np.asarray(row['margins'][0])
            last['raw_whole'] = replacement(offers, whole[10:]-whole[9], incumbent)
            for name, (scale, model) in estimators.items():
                values = features(row, reference, name)
                last[name] = replacement(offers, model.predict(scale.transform(values)), incumbent)
                if name != 'whole':
                    audits[name] = values[:, -1].tolist()
        ranks.append({k: row[k] for k in ('domain', 'qid', 'panel', 'size', 'prior_score',
                                          'current', 'docs')} | {'last': last, 'evidence_delta': audits})
    decision_seconds = time.perf_counter() - decisions_started
    fingerprint = digest(ranks)
    meta = {k: cache[k] for k in ('sources_sha256', 'input_sha256', 'checkpoint', 'cost')}
    if 'scoring_segments' in cache:
        meta['scoring_segments'] = cache['scoring_segments']
    if 'prompt_budget_sensitivity' in cache:
        meta['prompt_budget_sensitivity'] = cache['prompt_budget_sensitivity']
    write(args.output, {'rank_sha256': fingerprint, **meta, 'rows': ranks,
                        'decision_seconds': decision_seconds, 'fit_seconds': fit_seconds,
                        'head_reference_sizes': {d: len(ref) for d, (ref, _) in strategy.items()}})
    print(f'Frozen rank fingerprint {fingerprint}. Questions: {len(ranks)}.', flush=True)


def paired(values):
    rng = np.random.default_rng(20261130)
    estimates = {d: float(np.mean(v)) for d, v in values.items()}
    distributions = []
    for domain in sorted(values):
        v = np.asarray(values[domain])
        sample = rng.choice(v, size=(10000, len(v)), replace=True)
        distributions.append(sample.mean(axis=1))
    return {'point': float(np.mean(list(estimates.values()))),
            'ci95': np.percentile(np.mean(distributions, axis=0), [2.5, 97.5]).tolist(),
            'per_domain': estimates,
            'min_omit_one_domain': min(float(np.mean([v for d, v in estimates.items() if d != omit]))
                                       for omit in estimates)}


def grade_panel(rows, gold, steps):
    arms = (*ARMS, 'oracle')
    means = {a: defaultdict(list) for a in arms}
    coverage = {a: defaultdict(list) for a in arms}
    events = {a: Counter() for a in arms}
    baseline_domains = Counter(row['domain'] for row in rows)
    audit = Counter()
    wider_oracles = defaultdict(lambda: defaultdict(list))
    for row in rows:
        q = key(row)
        domain = q[0]
        current = row['current']
        incumbent = current[9]
        offers = row['docs'][10:]
        labels = gold[q]
        annotated = steps[domain].get(q[1], {})
        base = ndcg10(current, labels)
        if abs(base-row['prior_score']) > 1e-12:
            raise ValueError(f'Archived baseline does not reproduce on {q}')
        old_steps = {step for step, hits in annotated.items() if not hits.isdisjoint(current)}
        positive = next((d for d in offers if d in labels), incumbent)
        oracle = positive if incumbent not in labels else incumbent
        earliest_missing = next((i for i, doc in enumerate(current) if doc not in labels), None)
        best_exchange = current.copy()
        if earliest_missing is not None and positive != incumbent:
            best_exchange[earliest_missing] = positive
        wider_oracles['one_anywhere'][domain].append(ndcg10(best_exchange, labels))
        wider_oracles['reorder_ten'][domain].append(
            ndcg10(sorted(current, key=lambda d: d not in labels), labels))
        wider_oracles['rerank_union'][domain].append(
            ndcg10(sorted(row['docs'], key=lambda d: d not in labels), labels))
        last = row['last'] | {'oracle': oracle}
        if offers:
            audit['active_queries'] += 1
        for name, document in last.items():
            if document != incumbent and document not in offers:
                raise ValueError(f'Invalid exchange for {q} by {name}')
            order = current[:9] + [document]
            new = ndcg10(order, labels)
            means[name][domain].append(new)
            new_steps = {step for step, hits in annotated.items() if not hits.isdisjoint(order)}
            if annotated:
                coverage[name][domain].append(len(new_steps)/len(annotated))
            events[name].update(admitted=int(document != incumbent), beneficial=int(new > base),
                                harmful=int(new < base), steps_gained=len(new_steps-old_steps),
                                steps_lost=len(old_steps-new_steps))
        if offers:
            for j, doc in enumerate(offers):
                change = int(doc in labels) - int(incumbent in labels)
                change_type = {1: 'beneficial', -1: 'harmful', 0: 'neutral'}[change]
                delta = row['evidence_delta']
                audit[change_type+'_opportunities'] += 1
                if delta['focal'][j] > 1e-12:
                    audit[change_type+'_positive_focal'] += 1
                    if delta['head_maximum'][j] <= 1e-12:
                        audit[change_type+'_maximum_suppressed'] += 1
                        if delta['head_calibrated'][j] > 1e-12:
                            audit[change_type+'_restored_by_calibration'] += 1
    scores = {a: float(np.mean([np.mean(v) for v in means[a].values()])) for a in arms}
    contrast_pairs = [('head_calibrated', 'focal'), ('head_calibrated', 'current'),
                      ('head_maximum', 'focal'), ('focal', 'whole'), ('whole', 'current'),
                      ('raw_whole', 'current'), ('oracle', 'current')]
    contrasts = {}
    for a, b in contrast_pairs:
        contrasts[f'{a}_vs_{b}'] = paired({d: np.subtract(means[a][d], means[b][d])
                                          for d in baseline_domains})
    gate = all(contrasts[f'head_calibrated_vs_{ref}']['point'] >= .002 and
               contrasts[f'head_calibrated_vs_{ref}']['ci95'][0] > 0
               for ref in ('focal', 'current'))
    return {'queries': len(rows), 'domains': dict(sorted(baseline_domains.items())), 'scores': scores,
            'coverage': {a: float(np.mean([np.mean(v) for v in coverage[a].values()])) for a in arms},
            'wider_oracles': {a: float(np.mean([np.mean(v) for v in v_by_domain.values()]))
                              for a, v_by_domain in wider_oracles.items()},
            'counts': events, 'delta': contrasts, 'candidate_opportunities': audit, 'gate': gate}


def grade(args):
    archive = read(args.ranks)
    rows = archive['rows']
    if digest(rows) != archive['rank_sha256']:
        raise ValueError('Rank fingerprint differs from the frozen artifact')
    gold = qrels(args.data, rows)
    steps = {d: read_steps(args.data/d/'qrels_steps_train.txt') for d in {q[0] for q in gold}}
    panels = {str(size): grade_panel([r for r in rows if r['size'] == size], gold, steps)
              for size in SIZES}
    meta = {k: v for k, v in archive.items() if k != 'rows'}
    report = meta | {'panels': panels,
                     'pass_gate': all(panels[str(size)]['gate'] for size in (242, 191))}
    if args.reference_ranks:
        other = read(args.reference_ranks)
        if digest(other['rows']) != other['rank_sha256'] or archive['input_sha256'] != other['input_sha256']:
            raise ValueError('The sensitivity comparison needs aligned frozen inputs and rankings')
        values = {size: {arm: defaultdict(list) for arm in ARMS} for size in SIZES}
        for row, ref in zip(rows, other['rows'], strict=True):
            if (key(row), row['size'], row['current'], row['docs']) != (
                    key(ref), ref['size'], ref['current'], ref['docs']):
                raise ValueError('The candidate set changed in the sensitivity comparison')
            labels = gold[key(row)]
            prefix = row['current'][:9]
            for arm in ARMS:
                delta = ndcg10(prefix+[row['last'][arm]], labels) - ndcg10(prefix+[ref['last'][arm]], labels)
                values[row['size']][arm][row['domain']].append(delta)
        report['vs_original_budget'] = {size: {arm: paired(v) for arm, v in arms.items()}
                                        for size, arms in values.items()}
    write(args.output, report)
    print(json.dumps({size: {'scores': panel['scores'], 'counts': panel['counts'],
                             'evidence': panel['candidate_opportunities'], 'gate': panel['gate']}
                      for size, panel in panels.items()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('score')
    for name in ('archive-dir', 'checkpoint', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--max-len', type=int, default=640)
    p.add_argument('--pilot-only', action='store_true')
    p.add_argument('--reserve-offers', type=Path)
    p.add_argument('--base-scores', type=Path)
    p.set_defaults(run=score)
    for name, path, handler in (('rank', 'scores', rank), ('grade', 'ranks', grade)):
        stage = sub.add_parser(name)
        for argument in (path, 'data', 'output'):
            stage.add_argument('--'+argument, required=True, type=Path)
        if name == 'grade':
            stage.add_argument('--reference-ranks', type=Path)
        stage.set_defaults(run=handler)
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
