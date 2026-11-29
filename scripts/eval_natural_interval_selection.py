"""Test interval selection on unaltered TimeQA source windows."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from eval_evidence_preview_routing import digest, read, write


RELATIONS = {
    'P17': 'country containing the place',
    'P26': 'marriage partner', 'P27': 'country of citizenship',
    'P39': 'office or position held', 'P54': 'sports team membership',
    'P69': 'educational institution attended', 'P102': 'political party membership',
    'P106': 'occupation', 'P108': 'employer', 'P127': 'owner', 'P137': 'operator',
    'P286': 'head coach', 'P463': 'organization of which the subject was a member',
    'P488': 'chairperson', 'P551': 'place of residence', 'P749': 'parent organization',
    'P937': 'work location', 'P1037': 'director or manager', 'P1448': 'official name',
    'P6087': 'sports team coached',
}
YEAR = re.compile(r'(?<![\w/])(?:1[0-9]{3}|20[0-2][0-9])(?![\w/]|\s*(?:BCE|BC)\b)', re.I)
TOKENS = re.compile(r'\S+')
WINDOW_WORDS = 144
MAX_OPTIONS = 8
DIRECT = ('This passage provides evidence for the relationship in the requested year.',
          'This passage describes the relationship in another period and provides no evidence for the requested year.',
          'The relevant relationship or its time cannot be established from this passage.')
ARMS = ('direct', 'menu_direct', 'visible_locator', 'hidden_locator', 'calendar_only')


def dates(text):
    """Propose marked spans from adjacent numeric years without access to a query."""
    mentions = list(YEAR.finditer(text))
    options, seen = [], set()
    for first, last in zip(mentions, mentions[1:]):
        bounds = (int(first.group()), int(last.group()))
        if bounds[0] >= bounds[1] or last.start() - first.end() > 130 or bounds in seen:
            continue
        seen.add(bounds)
        options.append([*bounds, first.start(), last.end()])
        if len(options) == MAX_OPTIONS:
            break
    return options


def annotation_year(value):
    found = YEAR.search(str(value))
    return int(found.group()) if found else None


def annotations(record):
    out = []
    for bounds, answers in record['questions']:
        if len(bounds) != 2:
            continue
        lo, hi = map(annotation_year, bounds)
        if lo is None or hi is None or lo > hi:
            continue
        observed = []
        for x in answers:
            if not 0 <= x['para'] < len(record['paras']):
                continue
            text = record['paras'][x['para']][x['from']:x['end']].strip()
            if text == x['answer'].strip() and 2 <= len(text) <= 85:
                observed.append((x['para'], x['from'], x['end'], text))
        out.append((lo, hi, observed))
    return out


def plain(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def window(record, own, other):
    idx, a, b, answer = own
    text = record['paras'][idx]
    left, right = 0, len(text)
    if idx == other[0]:
        if b <= other[1]:
            right = (b + other[1]) // 2
        elif other[2] <= a:
            left = (other[2] + a + 1) // 2
        else:
            return None
    tokens = [m for m in TOKENS.finditer(text) if m.start() >= left and m.end() <= right]
    if not tokens:
        return None
    matching = [i for i, m in enumerate(tokens) if m.start() < b and m.end() > a]
    if not matching or len(matching) > WINDOW_WORDS:
        return None
    begin = min(max(0, matching[0] - WINDOW_WORDS // 2), max(0, len(tokens) - WINDOW_WORDS))
    stop = min(len(tokens), begin + WINDOW_WORDS)
    start, end = tokens[begin].start(), tokens[stop - 1].end()
    if start > a or end < b:
        return None
    extracted = text[start:end]
    normalized = f' {plain(extracted)} '
    if f' {plain(answer)} ' not in normalized or f' {plain(other[3])} ' in normalized:
        return None
    return {'source': [idx, start, end], 'text': extracted, 'options': dates(extracted)}


def family(record):
    available = annotations(record)
    opts = []
    for lo, hi, items in available:
        if hi - lo < 2 or len(items) != 1:
            continue
        y = (lo + hi) // 2
        choices = {plain(ans[3]) for a, b, spans in available if a <= y <= b for ans in spans}
        if choices == {plain(items[0][3])}:
            opts.append((lo, hi, y, items[0]))
    for x, y in sorted(combinations(opts, 2), key=lambda p: digest([record['index'], p])):
        if not (x[1] < y[0] or y[1] < x[0]) or plain(x[-1][3]) == plain(y[-1][3]):
            continue
        a, b = window(record, x[3], y[3]), window(record, y[3], x[3])
        if a is None or b is None:
            continue
        subject = record['paras'][0].strip()
        if not 2 <= len(subject) <= 100:
            continue
        # A question sequence and a source sequence with independent stable orders.
        docs = [a, b]
        source_order = [0, 1] if int(digest([record['index'], 'source']), 16) % 2 == 0 else [1, 0]
        query_order = [1, 0] if int(digest([record['index'], 'query']), 16) % 2 == 0 else [0, 1]
        examples = [x, y]
        years = [examples[i][2] for i in query_order]
        targets = [source_order.index(i) for i in query_order]
        row = {'id': record['index'], 'page': record['link'], 'relation': record['type'],
               'subject': subject, 'years': years, 'sources': [docs[i] for i in source_order]}
        check = {'id': row['id'], 'correct': targets,
                 'annotation_bounds': [list(examples[i][:2]) for i in query_order]}
        return row, check
    return None


def prepare(args):
    started = perf_counter()
    raw = args.source.read_bytes()
    seen = {row['page'] for p in args.previous for row in read(p)['rows']}
    prior = sorted(seen)
    if len(prior) != 125:
        raise ValueError('Expected the original 125 TimeQA pages')
    rows, truth = [], []
    for record in sorted(json.loads(raw), key=lambda r: r['index']):
        if record['link'] in seen or record['type'] not in RELATIONS:
            continue
        found = family(record)
        if found is not None:
            row, match = found
            rows.append(row)
            truth.append(match)
            seen.add(row['page'])
    if len(rows) < 30:
        raise ValueError(f'Too few natural paired source pages: {len(rows)}')
    checksum = digest(rows)
    print('Natural TimeQA pages', len(rows), dict(Counter(r['relation'] for r in rows)),
          'both interval menus', sum(all(d['options'] for d in r['sources']) for r in rows),
          'input hash', checksum, flush=True)
    write(args.truth, {'input_sha256': checksum, 'labels_sha256': digest(truth), 'rows': truth})
    return {'input_sha256': checksum, 'source_sha256': sha256(raw).hexdigest(),
            'prior_pages_sha256': digest(prior), 'prepare_seconds': perf_counter() - started, 'rows': rows}


def document_prompts(row, doc, arm, year):
    title = f"Page subject: {row['subject']}\nRequested relation: {RELATIONS[row['relation']]}\n"
    if arm != 'hidden_locator':
        title += f'Requested year: {year}\n'
    text = doc['text']
    menu = [f'Years {lo} to {hi}, characters {a} to {b}.' for lo, hi, a, b in doc['options']]
    if arm != 'direct':
        title += '\nProposed date pairs in source order. Adjacent years may refer to different facts.\n'
        title += '\n'.join(menu) + '\n'
    base = title + '\nOriginal source passage\n' + text
    if arm in ('direct', 'menu_direct'):
        task = 'Which verdict describes this passage for the requested relation and year? Choose one option number.'
        choices = DIRECT
    else:
        task = ('Which date pair bounds a fact about the requested relation for this subject in the passage? '
                'Choose a pair only if both years are tied to that fact. The requested year can disambiguate '
                'multiple facts but a matching year alone is insufficient. Choose one option number.')
        choices = ['No proposed date pair is linked to the requested relationship.', *menu]
    rotations = [[(i + k) % len(choices) for i in range(len(choices))] for k in range(3)]
    prompts = [base + '\n\n' + task + '\n' + '\n'.join(f'{j}. {choices[i]}' for j, i in enumerate(order))
               for order in rotations]
    return prompts, rotations


def aligned_probabilities(logits, rotations):
    aligned = np.mean([[row[order.index(i)] for i in range(len(order))]
                       for row, order in zip(logits, rotations)], axis=0)
    p = np.exp(aligned - aligned.max())
    return (p / p.sum()).tolist()


def gold_free_score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    packet = read(args.prepared)
    if packet['input_sha256'] != digest(packet['rows']):
        raise ValueError('Natural input packet changed')
    torch.set_num_threads(2)
    load_started = perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - load_started
    codes = [tok.encode(str(i), add_special_tokens=False) for i in range(MAX_OPTIONS + 1)]
    if any(len(x) != 1 for x in codes):
        raise ValueError('Expected single-token options')
    token_ids = [ids[0] for ids in codes]

    def infer(row, year, arm):
        stages = [document_prompts(row, doc, arm, year) for doc in row['sources']]
        prompts = [p for bundle, _ in stages for p in bundle]
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        rendered = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                            add_generation_prompt=True) + 'Decision: ' for p in prompts]
        x = tok(rendered, padding=True, add_special_tokens=False, return_tensors='pt')
        tokens = int(x['attention_mask'].sum())
        with torch.inference_mode():
            y = model(**x.to('cuda'), use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float().cpu().numpy()
        torch.cuda.synchronize()
        p = [aligned_probabilities(y[3 * i:3 * i + 3], orders) for i, (_, orders) in enumerate(stages)]
        work = {'inputs': len(prompts), 'batches': 1, 'tokens': tokens, 'seconds': perf_counter() - start,
                'peak_mib': torch.cuda.max_memory_allocated() / 2**20}
        return p, work

    rows = []
    for row in packet['rows']:
        eligible = all(d['options'] for d in row['sources'])
        runs = []
        for year in row['years']:
            probability = {}
            work, scores = {}, {}
            for arm in ARMS[:-1]:
                if arm == 'direct' or eligible:
                    probability[arm], work[arm] = infer(row, year, arm)
                else:
                    probability[arm], work[arm] = probability['direct'], work['direct']
                values = probability[arm]
                if arm in ('direct', 'menu_direct') or not eligible:
                    scores[arm] = [p[0] for p in values]
                else:
                    scores[arm] = [sum(p[j] for j, (a, b, _, _) in enumerate(doc['options'], 1) if a <= year <= b)
                                   for p, doc in zip(values, row['sources'])]
            scores['calendar_only'] = [int(any(a <= year <= b for a, b, _, _ in doc['options']))
                                       for doc in row['sources']]
            runs.append({'year': year, 'probabilities': probability, 'scores': scores, 'work': work})
        rows.append({k: row[k] for k in ('id', 'page', 'relation', 'years')} | {
            'eligible': eligible,
            'source_manifest': [({k: d[k] for k in ('source', 'options')} | {'text_sha256': digest(d['text'])})
                                for d in row['sources']], 'runs': runs})
        if len(rows) % 16 == 0:
            print('TimeQA original pages scored', len(rows), '/', len(packet['rows']), flush=True)
    return {k: packet[k] for k in ('input_sha256', 'source_sha256', 'prior_pages_sha256')} | {
        'hardware': torch.cuda.get_device_name(), 'checkpoint': args.model.name,
        'load_seconds': load_seconds, 'predictions_sha256': digest(rows), 'rows': rows}


def measure(rows):
    if not rows:
        return {'pages': 0}
    n = len(rows)
    samples = np.random.default_rng(20261129).integers(n, size=(5000, n))
    summary, means = {}, {}
    for arm in ARMS:
        signed = np.asarray([[r['scores'][arm][i] - r['scores'][arm][1 - i]
                              for r, i in zip(row['runs'], row['correct'])] for row in rows])
        credit = (signed > 0) + 0.5 * (signed == 0)
        means[arm] = credit.mean(axis=1)
        summary[arm] = {'accuracy': float(credit.mean()), 'strict_pair_accuracy': float((signed > 0).all(axis=1).mean()),
                        'correct': int((signed > 0).sum()), 'ties': int((signed == 0).sum())}
    effects = {}
    for ref in ('direct', 'menu_direct', 'hidden_locator', 'calendar_only'):
        d = means['visible_locator'] - means[ref]
        effects[ref] = {'point': float(d.mean()), 'ci95': np.quantile(d[samples].mean(axis=1), [.025, .975]).tolist()}
    return {'pages': n, 'arms': summary, 'visible_locator_minus': effects}


def date_strata(rows):
    split = {k: [] for k in ('neither', 'one', 'both')}
    for row in rows:
        for run, correct in zip(row['runs'], row['correct']):
            name = ('neither', 'one', 'both')[sum(run['scores']['calendar_only'])]
            split[name].append((run['scores'], correct))
    return {name: {'questions': len(items), 'wins_and_half_ties': {
        arm: sum(float(scores[arm][correct] > scores[arm][1 - correct]) +
                 0.5 * float(scores[arm][correct] == scores[arm][1 - correct])
                 for scores, correct in items) for arm in ARMS}} for name, items in split.items()}


def evaluate(args):
    result, annotations = read(args.scores), read(args.truth)
    if (digest(result['rows']) != result['predictions_sha256'] or
            result['input_sha256'] != annotations['input_sha256'] or
            digest(annotations['rows']) != annotations['labels_sha256']):
        raise ValueError('Natural rankings or registered evaluation inputs changed')
    expected = {r['id']: r for r in annotations['rows']}
    if expected.keys() != {r['id'] for r in result['rows']} or len(expected) != len(result['rows']):
        raise ValueError('Unexpected prediction population')
    rows = []
    for r in result['rows']:
        target = expected[r['id']]
        exact = [any(c[:2] == bound for c in r['source_manifest'][i]['options'])
                 for i, bound in zip(target['correct'], target['annotation_bounds'])]
        rows.append(r | {'correct': target['correct'], 'annotation_bounds': target['annotation_bounds'],
                         'annotated_pair_proposed': exact})
    summary = {subset: measure([r for r in rows if select(r)]) for subset, select in (
        ('all', lambda r: True), ('both_menus', lambda r: r['eligible']),
        ('both_exact_annotation_bounds', lambda r: all(r['annotated_pair_proposed'])))}
    work = {}
    for arm in ARMS[:-1]:
        counters = [run['work'][arm] for row in rows for run in row['runs']]
        w = {k: sum(r[k] for r in counters) for k in ('inputs', 'batches', 'tokens', 'seconds')}
        w['peak_mib'] = max(r['peak_mib'] for r in counters)
        n = len(counters)
        w['per_question'] = {k: w[k] / n for k in ('inputs', 'batches', 'tokens', 'seconds')}
        w['questions_per_second'] = n / w['seconds']
        w['gpu_hours_per_1000'] = w['seconds'] / n / 3.6
        work[arm] = w
    print('TimeQA natural', summary, flush=True)
    return result | {'rows': rows, 'labels_sha256': annotations['labels_sha256'], 'summary': summary,
                     'calendar_tie_diagnostic': date_strata(rows), 'work': work}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    prep, score, grade = [stages.add_parser(key) for key in ('prepare', 'score', 'evaluate')]
    prep.add_argument('--previous', nargs=2, type=Path, required=True)
    for mode, fields in ((prep, ('source', 'truth')), (score, ('prepared', 'model')), (grade, ('scores', 'truth'))):
        for name in (*fields, 'output'):
            mode.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.stage == 'prepare' and args.truth.exists()):
        parser.error('Use a fresh output path')
    result = {'prepare': prepare, 'score': gold_free_score, 'evaluate': evaluate}[args.stage](args)
    write(args.output, result)


if __name__ == '__main__':
    main()
