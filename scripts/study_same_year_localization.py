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


YEAR = re.compile(r'(?<![\w.])(?:1[5-9]\d{2}|20\d{2})(?![\w.])')
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
STOP = frozenset('a an the by if is are was were has have had with for from to in on as at or and of then when what how which who this that it its they their can could would did does do be been not'.split())
ROOT = Path('D:/RETECO')
PUBLIC = Path(__file__).resolve().parents[1] / 'results/analysis'
PREFIX = 'native_same_year_localization_20261210'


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


def score(work, model_path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    packet = read_json(work / 'pairs.private.json.gz')
    manifest = read_json(PUBLIC / f'{PREFIX}_inputs.json.gz')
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
        for view in (r['query'], ' '.join(YEAR.sub(' ', r['query']).split())):
            for w in r['windows']:
                q.append(view)
                d.append(w['text'])
    outputs, tokens, batches, clipped_queries = [], 0, 0, 0
    begun = perf_counter()
    with torch.inference_mode():
        for first in range(0, len(q), 16):
            queries = q[first:first+16]
            documents = d[first:first+16]
            query_ids = tokenizer(queries, add_special_tokens=False)['input_ids']
            doc_ids = tokenizer(documents, add_special_tokens=False)['input_ids']
            assert max(map(len, doc_ids)) <= 251
            clipped_queries += sum(len(ids) > 256 for ids in query_ids)
            items = [tokenizer.prepare_for_model(a[:256], b, add_special_tokens=True, return_attention_mask=True,
                                                 return_token_type_ids=False, verbose=False) for a, b in zip(query_ids, doc_ids, strict=True)]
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
    write_json(PUBLIC / f'{PREFIX}_scores.json.gz', dict(rows=predictions, sha256=digest(predictions), cost=cost,
               input_manifest_sha256=manifest['sha256'], model_sha256=sha(model_path / 'model.safetensors')))
    print(cost, flush=True)


def grade():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from analyze_bright_boundary_transfer import paired_intervals
    from evaluate_bright_full_pipeline import components

    packet = read_json(PUBLIC / f'{PREFIX}_scores.json.gz')
    manifest = read_json(PUBLIC / f'{PREFIX}_inputs.json.gz')
    assert digest(packet['rows']) == packet['sha256'] and packet['input_manifest_sha256'] == manifest['sha256']
    records = packet['rows']
    labels = np.array([r['domain'] for r in records])
    margins = []
    for r in records:
        a, b, c, d = r['logits']
        lexical = np.subtract(*r['features'])
        margins.append([a - b, c - d, *lexical])
    x = np.array(margins)
    estimates = np.zeros((len(records), 2))
    fit_info = {}
    begun = perf_counter()
    for domain in sorted(set(labels)):
        train, held = labels != domain, labels == domain
        train_counts = Counter(labels[train])
        weights = np.array([1 / train_counts[label] for label in labels[train]])
        weights /= weights.mean()
        fit_info[domain] = {}
        for model, width in enumerate((4, 6)):
            sample = x[train, :width]
            scale = np.maximum(sample.std(axis=0), 1e-6)
            classifier = LogisticRegression(C=1, fit_intercept=False, max_iter=1000)
            y = np.r_[np.ones(len(sample)), np.zeros(len(sample))]
            classifier.fit(np.r_[sample, -sample] / scale, y, sample_weight=np.tile(weights, 2))
            estimates[held, model] = classifier.decision_function(x[held, :width] / scale)
            fit_info[domain][str(width)] = dict(train=int(train.sum()), held=int(held.sum()), coefficients=classifier.coef_[0].tolist())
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


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'score', 'grade'))
    cli.add_argument('--root', type=Path, default=ROOT)
    args = cli.parse_args()
    work = args.root / 'experiments/same-year-localization-20261210'
    if args.stage == 'prepare':
        prepare(args.root / 'experiments/grounded-time-pairs-20261202/pairs.private.jsonl.gz', work)
    elif args.stage == 'score':
        score(work, args.root / 'models/bge-reranker-v2-m3')
    else:
        grade()
