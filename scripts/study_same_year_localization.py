"""Prepare, score and evaluate matched same-year excerpts from grounded TRAIN records."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import html
import json
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import unquote


YEAR = re.compile(r'(?<![\w.])(?:1[5-9]\d{2}|20\d{2})(?![\w.])')
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
STOP = frozenset('a an the by if is are was were has have had with for from to in on as at or and of then when what how which who this that it its they their can could would did does do be been not'.split())
ROOT = Path('D:/RETECO')
PUBLIC = Path(__file__).resolve().parents[1] / 'results/analysis'
PREFIX = 'native_same_year_localization_20261210'
TIMEQA = 'timeqa_same_year_localization_20261210'


def words(s):
    return WORD.findall(s.casefold())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_json(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def write_json(path, item):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf8') as stream:
        json.dump(item, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def matches(text, phrase):
    return re.finditer(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text)


def select(row):
    doc = row['normalized_document']
    raw = row['query']
    query = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', raw)).split())
    qwords = set(words(query)) - STOP
    event_names = set()
    years = set()
    for span in row['grounded_spans']:
        literal = doc[span['start']:span['end']]
        if span['kind'] == 'time_mentions':
            years.update(YEAR.findall(literal))
        if span['kind'] == 'passage_temporal_events' and len((set(words(literal)) - STOP) & qwords) >= 2:
            event_names.add(literal)
    if not years or not event_names:
        return []
    tokens = list(re.finditer(r'\S+', doc))
    begins = [m.start() for m in tokens]
    events = [(m.start(), m.end(), phrase) for phrase in sorted(event_names) for m in matches(doc, phrase)]
    dates = defaultdict(list)
    for m in YEAR.finditer(doc):
        if m.group() in years:
            dates[m.group()].append(m.start())
    key = [row['domain'], row['qid'], row['docid']]
    out = []
    for year, positions in dates.items():
        options = []
        for anchor in positions:
            center = bisect_right(begins, anchor) - 1
            if center < 20 or center + 20 >= len(tokens):
                continue
            start, end = begins[center - 20], tokens[center + 20].end()
            inside = [(a, b, s) for a, b, s in events if a < end and b > start]
            close = [(a, b, s) for a, b, s in inside if start <= a and b <= end
                     and abs(bisect_right(begins, a) - 1 - center) <= 12]
            options.append(dict(start=start, end=end, anchor=anchor - start, text=doc[start:end],
                                close=close, contains_event=bool(inside)))
        for target in (item for item in options if item['close']):
            a, b, event = min(target['close'], key=lambda item: (abs(item[0] - target['start'] - target['anchor']), item[0]))
            background = qwords - set(words(event))
            count = len(background & set(words(target['text'])))
            controls = [item for item in options if not item['contains_event'] and
                        (item['end'] <= target['start'] or item['start'] >= target['end'])]
            if not controls:
                continue
            foil = min(controls, key=lambda item: (abs(count - len(background & set(words(item['text'])))),
                                                   digest([*key, year, target['start'], item['start']])))
            private = [dict(text=x['text'], start=x['start'], end=x['end'], anchor=x['anchor']) for x in (target, foil)]
            assert all(len(x['text'].split()) == 41 and x['text'][x['anchor']:x['anchor']+4] == year for x in private)
            out.append(dict(domain=key[0], qid=key[1], docid=key[2], year=year, exact_query_year=year in YEAR.findall(query),
                            query=query, event=[a, b], windows=private))
    return out


def prepare(source, work):
    work.mkdir(parents=True, exist_ok=True)
    inventory = read_json(PUBLIC / 'grounded_time_pairs_manifest_20261202.json.gz')
    assert sha(source) == inventory['private_packet_sha256']
    selected = {}
    counts = Counter()
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            r = json.loads(line)
            key = r['domain'], r['qid'], r['docid']
            if r['official_relevance'] != 1:
                raise ValueError(f'Unexpected annotation provenance {key}')
            for candidate in select(r):
                marker = digest([*key, candidate['year'], [x['start'] for x in candidate['windows']]])
                if key not in selected or marker < selected[key][0]:
                    selected[key] = marker, candidate
            counts[r['domain']] += 1
    rows = [selected[k][1] for k in sorted(selected)]
    manifest = [dict(domain=r['domain'], qid=r['qid'], docid=r['docid'], year=r['year'], exact_query_year=r['exact_query_year'],
                     inputs_sha256=digest(r), windows=[[w['start'], w['end'], w['anchor']] for w in r['windows']], event=r['event']) for r in rows]
    assert rows
    write_json(work / 'pairs.private.json.gz', dict(rows=rows, sha256=digest(rows)))
    write_json(PUBLIC / f'{PREFIX}_inputs.json.gz', dict(rows=manifest, sha256=digest(manifest), source_sha256=sha(source), scanned=dict(counts)))
    print('Matched', len(rows), Counter(r['domain'] for r in rows), 'explicit', sum(r['exact_query_year'] for r in rows), flush=True)


def audit_reciprocal(source, output):
    source_hash = sha(source)
    inventory = read_json(PUBLIC / 'grounded_time_pairs_manifest_20261202.json.gz')
    if source_hash != inventory['private_packet_sha256'] or output.exists():
        raise ValueError('Use the original grounding packet and a fresh output')
    questions = defaultdict(set)
    alternatives = defaultdict(lambda: defaultdict(set))
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            doc = (row['domain'], row['docid'])
            questions[doc].add(row['qid'])
            for case in select(row):
                starts = tuple(window['start'] for window in case['windows'])
                alternatives[(*doc, case['year'])][starts].add(row['qid'])
    eligible = {(domain, doc) for domain, doc, _ in alternatives}
    shared = {doc for doc, qids in questions.items() if len(qids) > 1}
    reciprocal = Counter()
    for (domain, _, _), supports in alternatives.items():
        for (first, second), left in supports.items():
            if first < second:
                right = supports.get((second, first), set())
                reciprocal[domain] += len({tuple(sorted((a, b))) for a in left for b in right if a != b})
    write_json(output, dict(source_sha256=source_hash, source_documents=len(questions),
                           shared_source_documents=len(shared), same_year_eligible_documents=len(eligible),
                           shared_and_eligible=len(shared & eligible), reciprocal_cases=sum(reciprocal.values()),
                           reciprocal_cases_by_domain={d: n for d, n in reciprocal.items() if n}))


def features(query, window):
    q = words(query)
    valid = set(q) - STOP
    s = words(window['text'])
    left = words(window['text'][:window['anchor']])
    right = words(window['text'][window['anchor']+4:])
    # Paired with the 41-token window geometry used by both passages.
    global_overlap = len(valid & set(s)) / max(len(valid), 1)
    bigram = len(set(zip(q, q[1:])) & set(zip(s, s[1:]))) / max(len(q) - 1, 1)
    closest = {}
    for flank in (list(reversed(left)), right):
        for distance, token in enumerate(flank, 1):
            if token in valid:
                closest[token] = min(closest.get(token, distance), distance)
    return [global_overlap, bigram, sum(d <= 5 for d in closest.values()) / max(len(valid), 1),
            sum(1 / d for d in closest.values()) / max(len(valid), 1)]


def score(work, model_path, prefix, fixed_visible=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    packet = read_json(work / 'pairs.private.json.gz')
    manifest = read_json(PUBLIC / f'{prefix}_inputs.json.gz')
    rows = packet['rows']
    assert packet['sha256'] == digest(rows) and manifest['sha256'] == digest(manifest['rows'])
    assert [digest(r) for r in rows] == [m['inputs_sha256'] for m in manifest['rows']]
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=torch.float16,
                                                               local_files_only=True).eval().to('cuda')
    torch.cuda.synchronize()
    load_seconds = perf_counter() - tick
    q, d = [], []
    for r in rows:
        without = r['query'] if fixed_visible else ' '.join(YEAR.sub(' ', r['query']).split())
        for view in (r['query'], without):
            for w in r['windows']:
                q.append(view)
                d.append(w['text'])
    outputs, tokens, batches, clipped_queries = [], 0, 0, 0
    removed = []
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    probe_q, probe_d = 'Which event?', 'Existing event.'
    qa, db = tokenizer([probe_q, probe_d], add_special_tokens=False)['input_ids']
    assert tokenizer(probe_q, probe_d)['input_ids'] == [cls, *qa, sep, sep, *db, sep]
    begun = perf_counter()
    with torch.inference_mode():
        for first in range(0, len(q), 16):
            queries = q[first:first+16]
            documents = d[first:first+16]
            encoded = tokenizer(queries, add_special_tokens=False, return_offsets_mapping=fixed_visible)
            query_ids = encoded['input_ids']
            doc_ids = tokenizer(documents, add_special_tokens=False)['input_ids']
            assert max(map(len, doc_ids)) <= 251
            clipped_queries += sum(len(ids) > 256 for ids in query_ids)
            items = []
            for j, (a, b) in enumerate(zip(query_ids, doc_ids, strict=True)):
                visible = a[:256]
                if fixed_visible and (first + j) % 4 >= 2:
                    years = [(m.start(), m.end()) for m in YEAR.finditer(queries[j])]
                    filtered = [token for token, (left, right) in zip(visible, encoded['offset_mapping'][j][:256], strict=True)
                                if not any(left < end and start < right for start, end in years)]
                    removed.append(len(visible) - len(filtered))
                    visible = filtered
                items.append(dict(input_ids=[cls, *visible, sep, sep, *b, sep]))
            batch = tokenizer.pad(items, padding=True, return_tensors='pt')
            tokens += int(batch['attention_mask'].sum())
            scores = model(**batch.to('cuda')).logits.float().view(-1).cpu().tolist()
            outputs.extend(scores)
            batches += 1
    elapsed = perf_counter() - begun
    assert len(outputs) == len(rows) * 4
    predictions = [dict(domain=r['domain'], qid=r['qid'], docid=r['docid'], exact_query_year=r['exact_query_year'],
                        logits=outputs[4*i:4*i+4], features=[features(r['query'], w) for w in r['windows']]) for i, r in enumerate(rows)]
    cost = dict(sequences=len(q), forwards=batches, input_tokens=tokens, query_clipped_inputs=clipped_queries,
                seconds=elapsed, setup_seconds=load_seconds, gpu=torch.cuda.get_device_name(),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    tag = 'visible_mask_scores' if fixed_visible else 'scores'
    write_json(PUBLIC / f'{prefix}_{tag}.json.gz', dict(rows=predictions, sha256=digest(predictions), cost=cost,
               input_manifest_sha256=manifest['sha256'], model_sha256=sha(model_path / 'model.safetensors'), removed_tokens=removed))
    print(cost, flush=True)


def pair_margins(records):
    import numpy as np

    return np.array([[r['logits'][0] - r['logits'][1], r['logits'][2] - r['logits'][3],
                      *np.subtract(*r['features'])] for r in records])


def fit_pair(train, domains, width):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    counts = Counter(domains)
    weights = np.array([1 / counts[d] for d in domains])
    weights /= weights.mean()
    sample = train[:, :width]
    scale = np.maximum(sample.std(axis=0), 1e-6)
    clf = LogisticRegression(C=1, fit_intercept=False, max_iter=1000)
    y = np.r_[np.ones(len(sample)), np.zeros(len(sample))]
    clf.fit(np.r_[sample, -sample] / scale, y, sample_weight=np.tile(weights, 2))
    return clf.coef_[0] / scale


def grade():
    import numpy as np
    from analyze_bright_boundary_transfer import paired_intervals
    from evaluate_bright_full_pipeline import components

    packet = read_json(PUBLIC / f'{PREFIX}_scores.json.gz')
    manifest = read_json(PUBLIC / f'{PREFIX}_inputs.json.gz')
    assert digest(packet['rows']) == packet['sha256'] and packet['input_manifest_sha256'] == manifest['sha256']
    records = packet['rows']
    labels = np.array([r['domain'] for r in records])
    x = pair_margins(records)
    estimates = np.zeros((len(records), 2))
    fit_info = {}
    begun = perf_counter()
    for domain in sorted(set(labels)):
        train, held = labels != domain, labels == domain
        fit_info[domain] = {}
        for model, width in enumerate((4, 6)):
            coefficients = fit_pair(x[train], labels[train], width)
            estimates[held, model] = x[held, :width] @ coefficients
            fit_info[domain][str(width)] = dict(train=int(train.sum()), held=int(held.sum()), coefficients=coefficients.tolist())
    fitting_seconds = perf_counter() - begun
    methods = ('BGE', 'no_year_query_BGE', 'lexical', 'pair_model', 'pair_model_with_proximity')
    values = np.column_stack([x[:, :3], estimates])
    accuracy = np.where(values > 1e-8, 1., np.where(values < -1e-8, 0., .5))
    groups = [np.flatnonzero(labels == d) for d in sorted(set(labels))]
    majority_domain = Counter(labels).most_common(1)[0][0]
    shared = components([dict(corpus_sha256=r['domain'], positive_ids=['doc:' + r['docid'], 'q:' + r['qid']]) for r in records])
    inference = paired_intervals(records, groups, np.column_stack([accuracy[:, 4] - accuracy[:, 3], accuracy[:, 0] - accuracy[:, 1]]),
                                 sorted(set(labels)), ('proximity_minus_pair_model', 'original_minus_no_year'), shared)
    report = dict(methods=methods, micro=np.mean(accuracy, axis=0).tolist(),
                  macro=np.mean([accuracy[g].mean(0) for g in groups], axis=0).tolist(),
                  without_largest_domain=accuracy[labels != majority_domain].mean(0).tolist(), largest_domain=majority_domain,
                  explicit_year=np.mean(accuracy[[r['exact_query_year'] for r in records]], axis=0).tolist() if any(r['exact_query_year'] for r in records) else None,
                  paired=inference, fits=fit_info, fitting_seconds=fitting_seconds,
                  margins=values.tolist(), cost=packet['cost'], source=packet['sha256'])
    write_json(PUBLIC / f'{PREFIX}_results.json.gz', report)
    print(dict(zip(methods, report['macro'])), flush=True)


def prepare_timeqa(source, work):
    from eval_natural_interval_selection import RELATIONS, annotations, plain

    prior = read_json(PUBLIC / 'timeqa_natural_interval_20261129.json.gz')
    assert sha(source) == prior['source_sha256']
    old_pages = {r['page'] for r in prior['rows']}
    selected = []
    for page in read_json(source):
        facts = annotations(page)
        relation = RELATIONS.get(page['type'])
        if not facts or not relation:
            continue
        name = unquote(page['link'].split('/')[-1]).replace('_', ' ')
        groups = defaultdict(list)
        for i, para in enumerate(page['paras']):
            tokens = list(re.finditer(r'\S+', para))
            begins = [t.start() for t in tokens]
            for m in YEAR.finditer(para):
                center = bisect_right(begins, m.start()) - 1
                if center < 20 or center + 20 >= len(tokens):
                    continue
                start, end = begins[center - 20], tokens[center + 20].end()
                groups[m.group()].append(dict(para=i, start=start, end=end, anchor=m.start()-start, text=para[start:end]))
        pairs = []
        for year, candidates in groups.items():
            if len(candidates) < 2:
                continue
            current = [s for lo, hi, spans in facts if lo <= int(year) <= hi for s in spans]
            spans = {plain(x[3]) for x in current}
            if len(spans) != 1:
                continue
            answer = next(iter(spans))
            other = [s for lo, hi, spans in facts if not lo <= int(year) <= hi for s in spans if plain(s[3]) != answer]
            query = f'What was the {relation} of {name} in {year}?'
            background = (set(words(query)) - STOP) - set(words(answer))
            for target in candidates:
                local = [s for s in current if s[0] == target['para'] and target['start'] <= s[1] < s[2] <= target['end']]
                if not local:
                    continue
                anchor = target['start'] + target['anchor']
                text = page['paras'][target['para']]
                local = [s for s in local if len(text[min(s[1], anchor):max(s[1], anchor)].split()) <= 12]
                if not local:
                    continue
                alternatives = [f for f in candidates if (f['para'] != target['para'] or f['end'] <= target['start'] or f['start'] >= target['end'])
                                and not (' ' + answer + ' ') in (' ' + plain(f['text']) + ' ')]
                if not alternatives:
                    continue
                coverage = len(background & set(words(target['text'])))
                foil = min(alternatives, key=lambda f: (abs(coverage - len(background & set(words(f['text'])))),
                                                       digest([page['index'], year, f['para'], f['start']])))
                hard = any(a[0] == foil['para'] and foil['start'] <= a[1] < a[2] <= foil['end'] for a in other)
                pairs.append(dict(domain=page['type'], qid=page['index'], docid=page['link'], year=year, query=query,
                                  exact_query_year=True, event=list(local[0][:3]), windows=[target, foil],
                                  alternative_annotated=hard, previous_page=page['link'] in old_pages))
        if pairs:
            selected.append(min(pairs, key=digest))
    assert len({r['qid'] for r in selected}) == len(selected)
    rows = [dict(domain=r['domain'], qid=r['qid'], docid=r['docid'], year=r['year'], inputs_sha256=digest(r),
                 event=r['event'], alternative_annotated=r['alternative_annotated'], previous_page=r['previous_page'],
                 windows=[[w['para'], w['start'], w['end'], w['anchor']] for w in r['windows']]) for r in selected]
    write_json(work / 'pairs.private.json.gz', dict(rows=selected, sha256=digest(selected)))
    write_json(PUBLIC / f'{TIMEQA}_inputs.json.gz', dict(rows=rows, sha256=digest(rows), source_sha256=sha(source)))
    print('TimeQA matched', len(rows), 'pages', len({r['docid'] for r in rows}), 'hard', sum(r['alternative_annotated'] for r in rows), flush=True)


def grade_timeqa():
    import numpy as np
    from analyze_bright_boundary_transfer import paired_intervals

    native = read_json(PUBLIC / f'{PREFIX}_scores.json.gz')
    packet = read_json(PUBLIC / f'{TIMEQA}_scores.json.gz')
    manifest = read_json(PUBLIC / f'{TIMEQA}_inputs.json.gz')
    assert digest(native['rows']) == native['sha256'] and digest(packet['rows']) == packet['sha256']
    assert manifest['sha256'] == packet['input_manifest_sha256']
    train = pair_margins(native['rows'])
    target = pair_margins(packet['rows'])
    fit = {width: fit_pair(train, [r['domain'] for r in native['rows']], width) for width in (4, 6)}
    values = np.column_stack([target[:, :3], *(target[:, :w] @ c for w, c in fit.items())])
    accuracy = np.where(values > 1e-8, 1., np.where(values < -1e-8, 0., .5))
    methods = ('BGE', 'no_year_query_BGE', 'lexical', 'pair_model', 'pair_model_with_proximity')
    summaries = {}
    for name, mask in [('all', [True] * len(accuracy)), ('alternative_annotated', [r['alternative_annotated'] for r in manifest['rows']]),
                       ('unseen_in_previous_panel', [not r['previous_page'] for r in manifest['rows']])]:
        if any(mask):
            summaries[name] = dict(pairs=sum(mask), accuracy=dict(zip(methods, accuracy[mask].mean(0).tolist(), strict=True)))
    paired = paired_intervals(manifest['rows'], [np.arange(len(accuracy))],
                              np.column_stack([accuracy[:, 4] - accuracy[:, 3], accuracy[:, 0] - accuracy[:, 1]]),
                              ['TimeQA'], ('proximity_minus_pair_model', 'original_minus_no_year'), [r['docid'] for r in manifest['rows']])
    write_json(PUBLIC / f'{TIMEQA}_results.json.gz', dict(methods=methods, summaries=summaries, paired=paired,
               coefficients={k: v.tolist() for k, v in fit.items()}, scores=values.tolist(),
               source=packet['sha256'], training_source=native['sha256'], cost=packet['cost']))
    print(summaries, flush=True)


def grade_visible_mask(prefix):
    import numpy as np
    from analyze_bright_boundary_transfer import paired_intervals
    from evaluate_bright_full_pipeline import components

    manifest = read_json(PUBLIC / f'{prefix}_inputs.json.gz')
    original = read_json(PUBLIC / f'{prefix}_scores.json.gz')
    matched = read_json(PUBLIC / f'{prefix}_visible_mask_scores.json.gz')
    assert original['input_manifest_sha256'] == matched['input_manifest_sha256'] == manifest['sha256']
    assert original['model_sha256'] == matched['model_sha256']
    assert digest(matched['rows']) == matched['sha256'] and digest(original['rows']) == original['sha256']
    keys = lambda rows: [(r['domain'], r['qid'], r['docid']) for r in rows]
    assert keys(matched['rows']) == keys(original['rows']) == keys(manifest['rows'])
    before = np.array([r['logits'] for r in original['rows']])
    after = np.array([r['logits'] for r in matched['rows']])
    margins = np.column_stack([before[:, 0]-before[:, 1], before[:, 2]-before[:, 3], after[:, 0]-after[:, 1], after[:, 2]-after[:, 3]])
    hit = np.where(margins > 1e-8, 1., np.where(margins < -1e-8, 0., .5))
    assert np.array_equal(hit[:, 0], hit[:, 2]), 'Unexpected changed original ranking on replay'
    names = ('original_from_first_run', 'original_string_edit', 'original_replayed', 'visible_token_removal')
    rows = manifest['rows']
    if prefix == PREFIX:
        labels = np.array([r['domain'] for r in rows])
        domains = sorted(set(labels))
        groups = [np.flatnonzero(labels == d) for d in domains]
        cluster = components([dict(corpus_sha256=r['domain'], positive_ids=['d:' + r['docid'], 'q:' + r['qid']]) for r in rows])
    else:
        domains, groups = ['TimeQA'], [np.arange(len(rows))]
        cluster = [r['docid'] for r in rows]
    effects = np.column_stack([hit[:, 2]-hit[:, 3], hit[:, 3]-hit[:, 1]])
    contrasts = paired_intervals(rows, groups, effects, domains, ('original_minus_visible_mask', 'visible_mask_minus_string_edit'), cluster)
    removals = np.array(matched['removed_tokens']).reshape(-1, 2)
    assert len(removals) == len(rows) and np.array_equal(removals[:, 0], removals[:, 1])
    results = dict(micro=dict(zip(names, hit.mean(0).tolist(), strict=True)),
                   macro=dict(zip(names, np.mean([hit[g].mean(0) for g in groups], axis=0).tolist(), strict=True)),
                   max_baseline_logit_change=float(np.max(np.abs(before[:, :2]-after[:, :2]))),
                   pairs_with_removed_visible_tokens=int((removals[:, 0] > 0).sum()),
                   compared_pairs=len(rows), contrasts=contrasts, cost=matched['cost'], matched_scores_sha256=matched['sha256'])
    write_json(PUBLIC / f'{prefix}_visible_mask_results.json.gz', results)
    print(prefix, results['micro'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'score', 'grade', 'audit-reciprocal'))
    cli.add_argument('--dataset', choices=('native', 'timeqa'), default='native')
    cli.add_argument('--matched-mask', action='store_true')
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    base = args.root / 'experiments/same-year-localization-20261210'
    work = base if args.dataset == 'native' else base / 'timeqa'
    prefix = PREFIX if args.dataset == 'native' else TIMEQA
    if args.stage == 'audit-reciprocal':
        if args.dataset != 'native' or args.output is None:
            cli.error('audit-reciprocal requires the native dataset and --output')
        audit_reciprocal(args.root / 'experiments/grounded-time-pairs-20261202/pairs.private.jsonl.gz', args.output)
    elif args.stage == 'prepare' and args.dataset == 'timeqa':
        work.mkdir(exist_ok=True)
        prepare_timeqa(base / 'timeqa-annotated-test.json', work)
    elif args.stage == 'prepare':
        prepare(args.root / 'experiments/grounded-time-pairs-20261202/pairs.private.jsonl.gz', work)
    elif args.stage == 'score':
        score(work, args.root / 'models/bge-reranker-v2-m3', prefix, args.matched_mask)
    elif args.matched_mask:
        grade_visible_mask(prefix)
    elif args.dataset == 'timeqa':
        grade_timeqa()
    else:
        grade()
