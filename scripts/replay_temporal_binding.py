"""Reassign existing years in authentic passages and replay a bounded head swap."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from coverage_cf_bound import ndcg10, read_qrels


POS = 4
YEAR = r'(?:1[0-9]{3}|20[0-2][0-9])'
YEAR_TERM = re.compile(rf'(?<![\w/-])(?<!\d\.){YEAR}(?![\w/-]|\.\d|\s*(?:BCE|BC)\b)', re.I)
BOUNDARY = re.compile(r'\s*\[Additional excerpt\]\s*|(?<=[.!?])\s+')
TOKEN = re.compile(r'[a-z][a-z0-9]+')
TIME = re.compile(
    rf'\b(?:(?P<range>between|from)\s+(?P<first>{YEAR})\s+(?:and|to|through|until)\s+(?P<last>{YEAR})'
    rf'|(?P<op>before|after|prior to|subsequent to|earlier than|later than|since|until|as of|by|during|in)'
    rf'\s+(?:the year\s+)?(?P<year>{YEAR}))(?=\b)(?!\s*(?:[-–—/]\s*\d|BCE\b|BC\b))', re.I)
ARMS = ('current', 'direct', 'scoped', 'conditional', 'position', 'calendar')


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def write(path, obj):
    with gzip.open(path, 'xt', encoding='utf-8', compresslevel=5) as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def words(text):
    return {x for x in TOKEN.findall(text.lower()) if len(x) >= 3 and x not in ENGLISH_STOP_WORDS}


def question(text):
    candidates = []
    for phrase in BOUNDARY.split(text):
        if not phrase.endswith('?'):
            continue
        matches = list(TIME.finditer(phrase))
        if len(matches) != 1:
            continue
        match = matches[0]
        fields = match.groupdict()
        if fields['range']:
            a, b = int(fields['first']), int(fields['last'])
            if a >= b:
                continue
            scope = ['range', a, b]
        else:
            name = fields['op'].lower()
            if name in ('before', 'prior to', 'earlier than'):
                kind = 'lt'
            elif name in ('after', 'subsequent to', 'later than'):
                kind = 'gt'
            elif name in ('until', 'by'):
                kind = 'le'
            elif name == 'since':
                kind = 'ge'
            elif name == 'as of':
                # An as-of state is not established by a single dated mention.
                continue
            else:
                kind = 'eq'
            scope = [kind, int(fields['year'])]
        left, right = phrase[:match.start()].strip(), phrase[match.end():].strip()
        if not left:
            right = right.lstrip(', ').lstrip()
            right = right[:1].upper() + right[1:]
        null = re.sub(r'\s+([,?.!])', r'\1', ' '.join((left + ' ' + right).split()))
        if len(words(null)) >= 3 and null.endswith('?'):
            candidates.append((scope, phrase, null, match.group()))
    scopes = {tuple(c[0]) for c in candidates}
    return candidates[0] if len(scopes) == 1 else None


def compatible(scope, year):
    op, low = scope[:2]
    if op == 'range':
        return low <= year <= scope[2]
    return {'lt': year < low, 'gt': year > low, 'le': year <= low,
            'ge': year >= low, 'eq': year == low}[op]


def crossing_year(scope, year):
    lo = 1000
    hi = 2029
    return min((y for y in range(lo, hi+1) if compatible(scope, y) != compatible(scope, year)),
               key=lambda y: (abs(y-year), y), default=None)


def sentences(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        if match.start() > start:
            yield start, match.start()
        start = match.end()
    if start < len(text):
        yield start, len(text)


def exchange(text, s0, e0, s1, e1):
    if s0 > s1:
        s0, e0, s1, e1 = s1, e1, s0, e0
    if e0 > s1:
        raise ValueError('Overlapping edits')
    return text[:s0] + text[s1:e1] + text[e0:s1] + text[s0:e0] + text[e1:]


def envelope(text, a, b):
    if len(text[a:b].split()) > 164:
        return None
    remaining = 164 - len(text[a:b].split())
    prefix = list(re.finditer(r'\S+', text[:a]))
    suffix = list(re.finditer(r'\S+', text[b:]))
    move_left = min(len(prefix), remaining // 2)
    move_right = min(len(suffix), remaining - move_left)
    left = prefix[-move_left].start() if move_left else a
    right = b + suffix[move_right-1].end() if move_right else b
    return left, right


def prepare_edit(text, null, scope):
    vocabulary = words(null)
    options = []
    for start, stop in sentences(text):
        sentence = text[start:stop]
        years = list(YEAR_TERM.finditer(sentence))
        if len(years) != 1 or len(sentence.split()) < 5:
            continue
        link = len(words(sentence) & vocabulary)
        yr = years[0]
        options.append((link, start, stop, start + yr.start(), start + yr.end(), int(yr.group())))
    if not options:
        return None
    link, a, b, ya, yb, begin = max(options, key=lambda x: (x[0], -x[1]))
    # Reject tied question matches that disagree about which year belongs to the event.
    if link < 2 or len({row[-1] for row in options if row[0] == link}) > 1:
        return None
    other = [row for row in options if row[0] <= 1 and compatible(scope, begin) != compatible(scope, row[-1])]
    natural = [(row, span) for row in sorted(other, key=lambda x: (abs(x[1]-a),x[1]))
               if (span := envelope(text, min(a,row[1]), max(b,row[2]))) is not None]
    if natural:
        (other_link, c, d, yc, yd, end), (left, right) = natural[0]
        anchor = text[c:d]
        clean = text[left:right]
        original = clean
        kind = 'authentic_pair'
        rel_c, rel_d, rel_yc, rel_yd = c-left, d-left, yc-left, yd-left
        second = [c, d, yc, yd, end]
    else:
        end = crossing_year(scope, begin)
        span = envelope(text, a, b)
        if end is None or span is None:
            return None
        left, right = span
        anchor = f'Unrelated catalog note: a separate archive entry was created in {end}.'
        clean = text[left:right]
        original = clean + '\n' + anchor
        kind = 'catalog_control'
        rel_c, rel_d = len(clean)+1, len(original)
        rel_yc = original.rfind(str(end))
        rel_yd = rel_yc + 4
        second, other_link = [None, None, None, None, end], 0
    date_swap = exchange(original, ya-left, yb-left, rel_yc, rel_yd)
    position_swap = exchange(original, a-left, b-left, rel_c, rel_d)
    for altered in (date_swap, position_swap):
        if Counter(re.findall(r'\w+', original)) != Counter(re.findall(r'\w+', altered)):
            raise ValueError('An experimental edit changed the word multiset')
    return {'views': [original, date_swap, position_swap], 'target': [a, b, ya, yb, begin],
            'other': second, 'crop': [left, right], 'kind': kind, 'clean': clean,
            'sentences': [text[a:b], anchor], 'expected': 1 if compatible(scope, begin) else -1,
            'overlap': [link, other_link]}


def prepare(args):
    rows = []
    for file in args.inputs:
        for source in read(file)['per_query']:
            row = {k: source[k] for k in ('domain', 'qid', 'panel', 'current')}
            if source['docs'][:10] != row['current'] or len(set(row['current'])) != 10:
                raise ValueError('Unexpected candidate list in the source archive')
            found = question(source['query'])
            if found:
                scope, focus, null, expression = found
                seen = []
                for i, evidence in enumerate(source['excerpts'][:POS]):
                    item = prepare_edit(evidence, null, scope)
                    if item is not None:
                        seen.append({'position': i, **item})
                row.update(scope=scope, focus=focus, unrestricted=null, expression=expression, edits=seen)
                if seen:
                    row.update(query=source['query'], excerpts=source['excerpts'][:POS])
            rows.append(row)
    if len({(r['domain'], r['qid']) for r in rows}) != len(rows) or len(rows) != 883:
        raise ValueError('Expected the distinct 883 training-side panels')
    active = [r for r in rows if r.get('edits')]
    print('Parsed', sum('scope' in r for r in rows), 'active', len(active), 'edited documents',
          dict(Counter(e['kind'] for r in active for e in r['edits'])),
          'domains', sorted({r['domain'] for r in active}), flush=True)
    return {'fingerprint': digest(rows), 'rows': rows}


class Scorer:
    def __init__(self, kind, model):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.kind, self.torch = kind, torch
        torch.set_num_threads(2)
        started = perf_counter()
        if kind == 'qwen':
            from eval_balanced_evidence_pairs import QwenScorer
            from run_qwen3_rerank import INSTRUCT

            self.inner = QwenScorer(model)
            self.token = self.inner.token
            self.instruct = INSTRUCT
            self.template_len = len(self.inner.prefix) + len(self.inner.suffix)
        else:
            self.token = AutoTokenizer.from_pretrained(model, local_files_only=True)
            self.inner = AutoModelForSequenceClassification.from_pretrained(
                model, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
        torch.cuda.synchronize()
        self.load_seconds = perf_counter() - started

    def cap(self, text, limit):
        ids = self.token.encode(text, add_special_tokens=False, truncation=True, max_length=limit)
        return self.token.decode(ids, skip_special_tokens=True)

    def full_inputs(self, query, docs):
        if self.kind == 'qwen':
            return self.cap(query, 136), [self.cap(doc, 300) for doc in docs]
        return self.cap(query, 192), list(docs)

    def measured_lengths(self, query, docs):
        if self.kind == 'qwen':
            bodies = self.token([f'<Instruct>: {self.instruct}\n<Query>: {query}\n<Document>: {d}' for d in docs],
                                add_special_tokens=False)['input_ids']
            return [self.template_len + len(ids) for ids in bodies]
        return [len(ids) for ids in self.token([query]*len(docs), docs, verbose=False)['input_ids']]

    def score(self, query, docs):
        if self.kind == 'qwen':
            return self.inner.score(query, docs)
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        x = self.token([query]*len(docs), docs, padding=True, truncation='only_second', max_length=512,
                       return_tensors='pt')
        n = int(x['attention_mask'].sum())
        with torch.inference_mode():
            vals = self.inner(**x.to('cuda')).logits[:, 0].float().tolist()
        torch.cuda.synchronize()
        return vals, {'prompts': len(docs), 'forward_batches': 1, 'prompt_tokens': n,
                      'seconds': perf_counter()-start, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}


def score(args):
    packet = read(args.prepared)
    rows = packet['rows']
    if packet['fingerprint'] != digest(rows):
        raise ValueError('Prepared inputs changed')
    model = Scorer(args.kind, args.model)
    output, overflow = [], 0
    for row in rows:
        if not row.get('edits'):
            continue
        focus, null = row['focus'], row['unrestricted']
        valid = []
        for item in row['edits']:
            lengths = [model.measured_lengths(q, item['views']) for q in (focus, null)]
            if max(map(max, lengths)) > 512:
                overflow += 1
            else:
                valid.append(item | {'lengths': lengths})
        if not valid:
            continue
        by_position = {item['position']: item for item in valid}
        direct_text = [by_position[i]['clean'] if i in by_position else text
                       for i, text in enumerate(row['excerpts'])]
        full, docs = model.full_inputs(row['query'], direct_text)
        if args.kind == 'qwen':
            limit = 300
            while (largest := max(model.measured_lengths(full, docs))) > 512:
                # Budget only the full-question control, never the matched edits.
                limit -= max(4, largest-508)
                if limit < 16:
                    raise ValueError('Full-question prompts exceed the model budget')
                docs = [model.cap(d, limit) for d in direct_text]
        direct, stage = model.score(full, docs)
        costs = [stage]
        probes = []
        for item in valid:
            scores = []
            for view in (focus, null):
                values, cost = model.score(view, item['views'])
                scores.append(values)
                costs.append(cost)
            if [sum(s) for s in item['lengths']] != [s['prompt_tokens'] for s in costs[-2:]]:
                raise ValueError('A matched prompt changed or was truncated during scoring')
            probes.append({k: v for k, v in item.items() if k not in ('views', 'clean', 'sentences')} |
                          {'variant_hashes': [digest(x) for x in item['views']], 'scores': scores})
        output.append({k: row[k] for k in ('domain', 'qid', 'panel')} |
                      {'direct': direct, 'probes': probes, 'costs': costs})
        if len(output) % 10 == 0:
            print(args.kind, 'scored', len(output), 'topics', flush=True)
    print(args.kind, len(output), 'active topics,', overflow, 'edits over budget', flush=True)
    return {'fingerprint': packet['fingerprint'], 'checkpoint': args.model.name, 'kind': args.kind,
            'gpu': model.torch.cuda.get_device_name(), 'load_seconds': model.load_seconds,
            'overflow': overflow, 'rows': output}


def standardized(x):
    arr = np.asarray(x)
    return (arr - arr.mean()) / max(arr.std(), 1.e-8)


def decision(order, values):
    i = max(range(POS), key=lambda j: values[j])
    out = order.copy()
    out[0], out[i] = out[i], out[0]
    return out


def rank(row, scored):
    order = row['current']
    output = dict.fromkeys(ARMS, order)
    if not scored:
        return output
    direct = np.asarray(scored['direct'])
    prior = standardized([1 / np.log2(i+2) for i in range(POS)])
    base = prior + standardized(direct)
    corrections = {a: np.zeros(POS) for a in ARMS[2:]}
    scale = max(float(direct.std()), 1.e-8)
    for p in scored['probes']:
        i = p['position']
        (full, perm, moved), (null, nperm, nmoved) = p['scores']
        corrections['scoped'][i] = (full-perm)/scale
        corrections['conditional'][i] = ((full-perm)-(null-nperm))/scale
        corrections['position'][i] = ((full-moved)-(null-nmoved))/scale
        corrections['calendar'][i] = p['expected']
    output['direct'] = decision(order, base)
    for arm, shift in corrections.items():
        output[arm] = decision(order, base + shift.clip(-1, 1))
    return output


def paired(rows, arm, control):
    by_group = defaultdict(list)
    for r in rows:
        by_group[r['domain']].append(r['ndcg'][arm] - r['ndcg'][control])
    rng = np.random.default_rng(20261129)
    boot = [np.asarray(v)[rng.integers(len(v), size=(5000, len(v)))].mean(axis=1)
            for _, v in sorted(by_group.items())]
    means = {g: mean(v) for g, v in by_group.items()}
    omissions = [mean(value for g,value in means.items() if g != d) for d in means] if len(means)>1 else []
    return {'point': mean(means.values()), 'ci95': np.quantile(np.mean(boot, axis=0), [.025, .975]).tolist(),
            'minimum_domain_omission': min(omissions, default=None), 'domains': means}


def summarize(rows):
    return {'queries': len(rows), 'ndcg10': {a: mean(mean(r['ndcg'][a] for r in rows if r['domain']==d)
                                                   for d in sorted({r['domain'] for r in rows})) for a in ARMS},
            'changed': {a: sum(r['rankings'][a]!=r['rankings']['current'] for r in rows) for a in ARMS},
            'contrasts': {f'{a}_minus_{b}': paired(rows, a, b) for a,b in
                          (('direct','current'), ('scoped','direct'), ('conditional','current'),
                           ('conditional','direct'), ('conditional','scoped'), ('conditional','position'),
                           ('conditional','calendar'))}}


def measure_probes(scores, reviewed):
    buckets = defaultdict(list)
    for row in scores:
        for item in row['probes']:
            a, b, c = item['scores'][0]
            p, q, r = item['scores'][1]
            sign = item['expected']
            stats = [(a-b)*sign, ((a-b)-(p-q))*sign, ((a-c)-(p-r))*sign, (p-q)*sign]
            buckets['lexically_selected'].append(stats)
            buckets[item['kind']].append(stats)
            if (row['domain'], row['qid'], item['position']) in reviewed:
                buckets['reviewed'].append(stats)
    return {k: {'observations': len(v), 'by_signal': {
                label: {'agree':sum(x>0 for x in col), 'tie':sum(x==0 for x in col), 'opposed':sum(x<0 for x in col),
                        'mean_signed_change':mean(col)} for label,col in
                zip(('scoped','conditional','position','unrestricted'), zip(*v))}}
            for k,v in buckets.items()}


def evaluate(args):
    inputs, model = read(args.prepared), read(args.scores)
    if inputs['fingerprint'] != model['fingerprint'] or digest(inputs['rows']) != inputs['fingerprint']:
        raise ValueError('Inputs differ from the scored packet')
    cases = {(r['domain'],r['qid']): r for r in model['rows']}
    rows = []
    for row in inputs['rows']:
        key = row['domain'], row['qid']
        predictions = rank(row, cases.get(key))
        rows.append({k:row[k] for k in ('domain','qid','panel')} |
                    {'rankings': predictions, 'active': key in cases})
    ranked = digest(rows)
    print('frozen rank digest', ranked, flush=True)
    gold = {d: read_qrels(args.data/d/'qrels_train.txt') for d in sorted({r['domain'] for r in rows})}
    for r in rows:
        positives = gold[r['domain']][r['qid']]
        r['ndcg'] = {a: ndcg10(order, positives) for a,order in r['rankings'].items()}
        r['first_rel'] = {a:order[0] in positives for a,order in r['rankings'].items()}
    selected = [r for r in rows if r['active']]
    if not selected:
        raise ValueError('No scorable eligible candidates')
    review = set()
    if args.review:
        reviewed = json.loads(args.review.read_text(encoding='utf-8'))
        if reviewed['fingerprint'] != inputs['fingerprint']:
            raise ValueError('Score-blind audit is for different inputs')
        review = {(r['domain'], r['qid'], r['position']) for r in reviewed['records'] if r['clear']}
    stages = [x for row in model['rows'] for x in row['costs']]
    totals = {k: sum(x[k] for x in stages) for k in ('seconds','prompts','forward_batches','prompt_tokens')}
    total = totals['seconds']
    costs = {'totals': totals, 'seconds_per_active_query': total/len(selected),
             'peak_allocated_mib': max(x['peak_allocated_mib'] for x in stages),
             'active_query_throughput': len(selected)/total,
             'gpu_hours_per_1000_active_queries': total/len(selected)*1000/3600}
    result = {'rank_fingerprint': ranked, 'all': summarize(rows), 'selected': summarize(selected),
              'probe': measure_probes(model['rows'], review), 'inference': costs,
              'model_pass': model, 'per_query': rows}
    print('all', result['all']['ndcg10'], 'selected', result['selected']['ndcg10'], flush=True)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    p = stages.add_parser('prepare')
    p.add_argument('--inputs', type=Path, nargs=3, required=True)
    s = stages.add_parser('score')
    s.add_argument('--model', type=Path, required=True)
    s.add_argument('--kind', choices=('qwen','mixedbread'), required=True)
    e = stages.add_parser('evaluate')
    e.add_argument('--scores', type=Path, required=True)
    e.add_argument('--data', type=Path, required=True)
    e.add_argument('--review', type=Path)
    for stage in (s, e):
        stage.add_argument('--prepared', type=Path, required=True)
    for stage in (p, s, e):
        stage.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    func = {'prepare':prepare,'score':score,'evaluate':evaluate}[args.stage]
    write(args.output, func(args))


if __name__ == '__main__':
    main()
