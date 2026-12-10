"""Test exact year-token deletion on preselected document ranking candidates."""
import argparse
from collections import Counter, defaultdict, deque
import math
from pathlib import Path
import re
from time import perf_counter

from study_same_year_localization import PUBLIC, ROOT, YEAR, digest, read_json, sha, write_json


VIEWS = ('full', 'masked', 'placebo')
POLICIES = ('reference', *VIEWS, 'group_mask', 'group_placebo')
DATE = '20261210'


def artifact(dataset, stage):
    return PUBLIC / f'{dataset}_year_conditioned_ranking_{DATE}_{stage}.json.gz'


def token_views(tokenizer, text, key):
    raw = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    visible = raw['input_ids'][:256]
    offsets = raw['offset_mapping'][:256]
    if not offsets:
        return None
    years = [m for m in YEAR.finditer(text) if m.end() <= offsets[-1][1]]
    if not years:
        return None
    positions = {i for i, (a, b) in enumerate(offsets) if any(a < m.end() and m.start() < b for m in years)}
    choices = [i for i, (a, b) in enumerate(offsets) if i not in positions and re.search('[A-Za-z]', text[a:b])]
    if len(choices) < len(positions):
        return None
    ordered = sorted(choices, key=lambda i: (min(abs(j-i) for j in positions), digest([key, i])))
    placebo = set(ordered[:len(positions)])
    variants = dict(full=visible, masked=[t for i, t in enumerate(visible) if i not in positions],
                    placebo=[t for i, t in enumerate(visible) if i not in placebo])
    assert len(variants['masked']) == len(variants['placebo']) == len(visible) - len(positions)
    return sorted({m.group() for m in years}), variants


def window_entry(tokenizer, doc, text, years, index):
    tokens = tokenizer(text, add_special_tokens=False)['input_ids'][:250]
    seen = sorted(set(years) & set(YEAR.findall(tokenizer.decode(tokens))))
    return dict(doc=doc, tokens=tokens, seen=seen, window=index)


def native_inputs(root, tokenizer):
    from run_chunk_rerank import windows_of
    from train_ce import clean_query, compose_query, split_raw_query
    from score_query_fusion_ce import digest as source_digest

    grouped = defaultdict(list)
    for fold in range(3):
        prefix = f'native_crossfit_fold{fold}'
        reference = read_json(PUBLIC / f'{prefix}_rankings_20261203.json.gz')
        frozen = read_json(PUBLIC / f'{prefix}_zero_scores_20261203.json.gz')
        source = read_json(root / f'experiments/native-crossfit-20261203/fold{fold}/held-inputs.private.json.gz')
        assert source_digest(reference['rows']) == reference['sha256']
        assert source_digest(frozen['rows']) == frozen['row_sha256'] == reference['score_hashes']['zero']
        assert source_digest(source['rows']) == source['input_sha256'] == frozen['input_sha256']
        for q, old, cache in zip(source['rows'], reference['rows'], frozen['rows'], strict=True):
            assert q['qid'] == old['qid'] == cache['qid'] and q['docs'] == cache['docs']
            title, body = split_raw_query(q['query'])
            text = compose_query(clean_query(title), clean_query(body), 'full', 0)
            key = q['domain'], q['qid']
            variants = token_views(tokenizer, text, key)
            if variants is None:
                continue
            years, tokens = variants
            entries = {doc: r['window_scores'] for doc, r in zip(cache['docs'], cache['documents'], strict=True)}
            top = old['ranks']['tuned/fusion'][:20]
            assert len(top) == len(set(top)) == 20
            chosen = [(doc, max(range(len(entries[doc])), key=entries[doc].__getitem__), len(entries[doc])) for doc in top]
            grouped[q['domain']].append(dict(domain=q['domain'], qid=q['qid'], years=years, queries=tokens,
                                             selected=chosen, reference_sha256=reference['sha256'], pool=old['dense']))
    rows = []
    for domain, items in sorted(grouped.items()):
        cases, families = [], set()
        for row in sorted(items, key=lambda r: digest([DATE, domain, r['qid']])):
            family = row['qid'].rsplit('_', 1)[0]
            if family not in families:
                families.add(family)
                cases.append(row)
            if len(cases) == 8:
                break
        wanted = {doc for r in cases for doc, _, _ in r['selected']}
        texts = {}
        with (root / 'data/track1_tempo' / domain / 'documents.jsonl').open(encoding='utf8') as stream:
            import json
            for line in stream:
                doc = json.loads(line)
                if doc['id'] in wanted:
                    texts[doc['id']] = doc['content']
        assert set(texts) == wanted
        windows = {d: windows_of(tokenizer, t, 250, 192) for d, t in texts.items()}
        for row in cases:
            docs = []
            for doc, winner, count in row.pop('selected'):
                assert len(windows[doc]) == count
                docs.append(window_entry(tokenizer, doc, windows[doc][winner], row['years'], winner))
            rows.append(dict(**row, documents=docs))
        print(domain, 'selected', len(cases), 'eligible', len(items), flush=True)
    return rows


def timeqa_source(root):
    path = root / 'experiments/same-year-localization-20261210/timeqa-annotated-test.json'
    assert sha(path) == read_json(PUBLIC / 'timeqa_same_year_localization_20261210_inputs.json.gz')['source_sha256']
    return {r['index']: r for r in read_json(path)}


def bm25(terms, blocks):
    docs = [Counter(re.findall(r'\w+', b.casefold())) for b in blocks]
    df = Counter(word for d in docs for word in d)
    totals = [sum(d.values()) for d in docs]
    mean = sum(totals) / len(docs)
    scores = []
    for d, total in zip(docs, totals, strict=True):
        scale = 1.2 * (0.25 + 0.75 * total / max(mean, 1))
        scores.append(sum(math.log1p((len(docs) - df[w] + .5) / (df[w] + .5)) * (d[w] * 2.2) / (d[w] + scale)
                          for w in terms if d[w]))
    return scores


def timeqa_inputs(root, tokenizer):
    from run_chunk_rerank import windows_of

    pages = timeqa_source(root)
    previous = read_json(root / 'experiments/same-year-localization-20261210/timeqa/pairs.private.json.gz')
    assert digest(previous['rows']) == previous['sha256']
    manifest = read_json(PUBLIC / 'timeqa_same_year_localization_20261210_inputs.json.gz')
    assert [digest(q) for q in previous['rows']] == [r['inputs_sha256'] for r in manifest['rows']]
    rows = []
    for q in previous['rows']:
        page = pages[q['qid']]
        years, variants = token_views(tokenizer, q['query'], q['qid'])
        terms = set(re.findall(r'\w+', q['query'].casefold()))
        texts = page['paras']
        scores = bm25(terms, texts)
        selected = sorted(range(len(texts)), key=lambda j: (-scores[j], j))[:20]
        docs = []
        for j in selected:
            windows = windows_of(tokenizer, texts[j], 250, 192)
            i = max(range(len(windows)), key=lambda k: len(terms & set(re.findall(r'\w+', windows[k].casefold()))))
            docs.append(window_entry(tokenizer, str(j), windows[i], years, i))
        rows.append(dict(domain='TimeQA', qid=q['qid'], page=q['docid'], years=years, queries=variants,
                         documents=docs, pool=[str(j) for j in range(len(texts))], previous_page=q['previous_page']))
    return rows


def prepare(root, dataset, work):
    from transformers import AutoTokenizer

    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root / 'models/bge-reranker-v2-m3', local_files_only=True)
    rows = (native_inputs if dataset == 'native' else timeqa_inputs)(root, tokenizer)
    assert rows and len({(r['domain'], r['qid']) for r in rows}) == len(rows)
    work.mkdir(parents=True, exist_ok=True)
    write_json(work / f'{dataset}.private.json.gz', dict(rows=rows, sha256=digest(rows)))
    public = [dict(domain=r['domain'], qid=r['qid'], years=r['years'], inputs_sha256=digest(r),
                   candidates=[[d['doc'], d['window'], d['seen']] for d in r['documents']]) for r in rows]
    write_json(artifact(dataset, 'inputs'), dict(rows=public, sha256=digest(public), seconds=perf_counter()-started))
    print(dataset, 'sealed inputs', len(rows), sum(len(r['documents']) for r in rows), flush=True)


def order(documents, logits):
    import numpy as np

    size = len(documents)
    base = -np.log1p(np.arange(size, dtype=float))
    base = (base - base.mean()) / max(float(base.std()), 1e-12)
    full = np.array(logits['full'])
    standard = max(float(full.std()), 1e-12)
    scores = {v: base + (np.array(logits[v]) - full.mean()) / standard for v in VIEWS}
    ranks = {v: np.argsort(-scores[v], kind='stable').tolist() for v in VIEWS}
    groups = defaultdict(list)
    for pos, idx in enumerate(ranks['full']):
        key = tuple(documents[idx]['seen'])
        if key:
            groups[key].append(pos)
    for variant in ('masked', 'placebo'):
        output = ranks['full'].copy()
        for positions in groups.values():
            ordered = sorted((output[p] for p in positions), key=lambda i: -scores[variant][i])
            for p, i in zip(positions, ordered, strict=True):
                output[p] = i
        ranks['group_mask' if variant == 'masked' else 'group_placebo'] = output
    ranks['reference'] = list(range(size))
    opportunity = any(p[0] < 10 and len(p) > 1 for p in groups.values())
    return {k: [documents[i]['doc'] for i in v] for k, v in ranks.items()}, opportunity


def cross_rank(slots, order, years):
    def group(doc):
        return ('shared', years[doc]) if years[doc] else ('single', doc)

    available = defaultdict(deque)
    for doc in order:
        available[group(doc)].append(doc)
    return [available[group(doc)].popleft() for doc in slots]


def score(root, dataset, work):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    bundle = read_json(work / f'{dataset}.private.json.gz')
    manifest = read_json(artifact(dataset, 'inputs'))
    rows = bundle['rows']
    assert digest(rows) == bundle['sha256'] and digest(manifest['rows']) == manifest['sha256']
    assert [digest(r) for r in rows] == [r['inputs_sha256'] for r in manifest['rows']]
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    model_path = root / 'models/bge-reranker-v2-m3'
    started = perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, torch_dtype=torch.float16,
                                                               local_files_only=True).eval().to('cuda')
    torch.cuda.synchronize()
    loading = perf_counter() - started
    cls, sep = tok.cls_token_id, tok.sep_token_id
    result, tokens, padded, forwards, sequences = [], 0, 0, 0, 0
    elapsed_model = 0.
    with torch.inference_mode():
        for i, query in enumerate(rows, 1):
            begun = perf_counter()
            docs = query['documents']
            predictions = {}
            for mode in VIEWS:
                items = [dict(input_ids=[cls, *query['queries'][mode], sep, sep, *d['tokens'], sep]) for d in docs]
                outputs = []
                for first in range(0, len(items), 16):
                    batch = tok.pad(items[first:first+16], padding=True, return_tensors='pt')
                    assert batch['input_ids'].shape[1] <= 510
                    tokens += int(batch['attention_mask'].sum())
                    padded += batch['input_ids'].numel()
                    outputs.extend(model(**batch.to('cuda')).logits.float().view(-1).cpu().tolist())
                    forwards += 1
                predictions[mode] = outputs
                sequences += len(items)
            elapsed_model += perf_counter() - begun
            ranks, opportunity = order(docs, predictions)
            row = {key: query[key] for key in ('domain', 'qid', 'pool', 'page', 'previous_page') if key in query}
            result.append(dict(**row, opportunity=opportunity, ranks=ranks, scores=predictions))
            if i % 10 == 0:
                print(dataset, i, '/', len(rows), flush=True)
    cost = dict(batch_forwards=forwards, windows=sequences, input_tokens=tokens, padded_tokens=padded,
                score_seconds=elapsed_model, setup_seconds=loading, gpu=torch.cuda.get_device_name(),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write_json(artifact(dataset, 'ranks'), dict(rows=result, sha256=digest(result), input_sha256=manifest['sha256'],
               model_sha256=sha(model_path / 'model.safetensors'), cost=cost))
    print(dataset, cost, flush=True)


def grade(root, dataset):
    import numpy as np
    from analyze_bright_boundary_transfer import paired_intervals
    from check_head_release import label_bank
    from eval_natural_interval_selection import annotations
    from evaluate_bright_full_pipeline import components
    from ir_metrics import ndcg_at_k

    prediction = read_json(artifact(dataset, 'ranks'))
    manifest = read_json(artifact(dataset, 'inputs'))
    raw = prediction['rows']
    assert digest(raw) == prediction['sha256'] and manifest['sha256'] == prediction['input_sha256']
    candidate_metadata = {(r['domain'], r['qid']): {doc: tuple(years) for doc, _, years in r['candidates']}
                          for r in manifest['rows']}
    if dataset == 'native':
        gold = label_bank(raw, root / 'data/track1_tempo', None, 'reteco')
    else:
        pages = timeqa_source(root)
        previous = read_json(PUBLIC / 'timeqa_same_year_localization_20261210_inputs.json.gz')
        assert digest(previous['rows']) == previous['sha256']
        target_years = {r['qid']: r['year'] for r in previous['rows']}
        gold = {}
        for row in manifest['rows']:
            qid = row['qid']
            assert target_years[qid] in row['years']
            year = int(target_years[qid])
            gold['TimeQA', qid] = {str(p) for a, b, spans in annotations(pages[qid]) if a <= year <= b for p, _, _, _ in spans}
    rows = []
    discount = 1 / np.log2(np.arange(10) + 2)
    for r in raw:
        positives = gold[r['domain'], r['qid']]
        assert positives
        baseline = r['ranks']['reference']
        assert all(len(v) == len(baseline) and set(v) == set(baseline) for v in r['ranks'].values())
        metrics = {k: ndcg_at_k(v, positives) for k, v in r['ranks'].items()}
        years = candidate_metadata[r['domain'], r['qid']]
        initial = r['ranks']['full']
        slots = defaultdict(list)
        for i, doc in enumerate(initial):
            if years[doc]:
                slots[years[doc]].append(i)
        oracle = initial.copy()
        for positions in slots.values():
            chosen = sorted((initial[i] for i in positions), key=lambda doc: doc not in positives)
            for i, doc in zip(positions, chosen, strict=True):
                oracle[i] = doc
        assert all([years[d] for d in r['ranks'][k]] == [years[d] for d in initial] for k in ('group_mask', 'group_placebo'))
        oracle_group = ndcg_at_k(oracle, positives)
        oracle_twenty = ndcg_at_k(list(positives & set(initial)), positives)
        assert metrics['group_mask'] <= oracle_group + 1e-12 <= oracle_twenty + 2e-12
        masked = r['ranks']['masked']
        slots_only = ndcg_at_k(cross_rank(masked, initial, years), positives)
        within_only = ndcg_at_k(cross_rank(initial, masked, years), positives)
        actual_full, actual_masked = metrics['full'], metrics['masked']
        across = .5 * (slots_only - actual_full + actual_masked - within_only)
        within = .5 * (within_only - actual_full + actual_masked - slots_only)
        assert abs(across + within - (actual_masked - actual_full)) < 1e-12
        idcg = discount[:len(positives)].sum()
        def graded(rank):
            return {d: w / idcg for d, w in zip(rank, discount) if d in positives}
        a, b = map(graded, (r['ranks']['full'], r['ranks']['group_mask']))
        members = sum(b[d] for d in b.keys()-a.keys()) - sum(a[d] for d in a.keys()-b.keys())
        reorder = sum(b[d]-a[d] for d in b.keys() & a.keys())
        assert abs(members+reorder-(metrics['group_mask']-metrics['full'])) < 1e-12
        extra = {k: r[k] for k in ('page', 'previous_page') if k in r}
        rows.append(dict(domain=r['domain'], qid=r['qid'], **extra, scores=metrics, opportunity=r['opportunity'],
                         pool_recall=len(positives & set(r['pool']))/len(positives), shortlist_recall=len(positives & set(baseline))/len(positives),
                         member_delta=members, order_delta=reorder, positive_ids=sorted(positives),
                         oracle_group=oracle_group, oracle_twenty=oracle_twenty,
                         across_group_effect=across, within_group_effect=within,
                         cross_slots_only_score=slots_only, cross_within_only_score=within_only,
                         cross_matches_policy=cross_rank(initial, masked, years) == r['ranks']['group_mask'],
                         can_cross_ten=any(group[0] < 10 <= group[-1] for group in slots.values())))
    cohorts = {'all': rows, 'opportunity': [r for r in rows if r['opportunity']],
               'can_cross_ten': [r for r in rows if r['can_cross_ten']]}
    if dataset == 'timeqa':
        cohorts['unused_pages'] = [r for r in rows if not r['previous_page']]
    summaries = {}
    for name, subset in cohorts.items():
        if not subset:
            continue
        domains = sorted({r['domain'] for r in subset})
        groups = [np.array([i for i, r in enumerate(subset) if r['domain'] == d]) for d in domains]
        values = np.array([[r['scores'][m] for m in POLICIES] for r in subset])
        dif = dict(group_vs_full=values[:, 4]-values[:, 1], group_vs_placebo=values[:, 4]-values[:, 5],
                   group_vs_reference=values[:, 4]-values[:, 0], global_vs_full=values[:, 2]-values[:, 1])
        dif['across_group_effect'] = [r['across_group_effect'] for r in subset]
        dif['within_group_effect'] = [r['within_group_effect'] for r in subset]
        if dataset == 'native':
            cluster = components([dict(corpus_sha256=r['domain'], positive_ids=['doc:'+d for d in r['positive_ids']]+
                                       ['family:'+r['qid'].rsplit('_', 1)[0]]) for r in subset])
        else:
            cluster = [r['page'] for r in subset]
        macro = np.mean([values[g].mean(0) for g in groups], axis=0)
        inference = paired_intervals(subset, groups, np.column_stack(list(dif.values())), domains, tuple(dif), cluster)
        summaries[name] = dict(queries=len(subset), domain_counts=dict(zip(domains, map(len, groups), strict=True)),
            macro=dict(zip(POLICIES, macro.tolist(), strict=True)), paired=inference,
            accounted={k: float(np.mean([np.mean([subset[i][k] for i in g]) for g in groups]))
                       for k in ('pool_recall', 'shortlist_recall', 'member_delta', 'order_delta',
                                 'oracle_group', 'oracle_twenty', 'cross_slots_only_score', 'cross_within_only_score',
                                 'cross_matches_policy')})
    write_json(artifact(dataset, 'results'), dict(rows=rows, summaries=summaries, cost=prediction['cost'], ranks_sha256=prediction['sha256']))
    print(dataset, summaries['all']['macro'], flush=True)


def verify(dataset):
    import pytrec_eval

    ranks = read_json(artifact(dataset, 'ranks'))
    results = read_json(artifact(dataset, 'results'))
    rows = results['rows']
    assert ranks['sha256'] == results['ranks_sha256'] == digest(ranks['rows'])
    assert [(r['domain'], r['qid']) for r in rows] == [(r['domain'], r['qid']) for r in ranks['rows']]
    labels = {str(i): {d: 1 for d in row['positive_ids']} for i, row in enumerate(rows)}
    scorer = pytrec_eval.RelevanceEvaluator(labels, {'ndcg_cut.10'})
    error = 0.
    for method in POLICIES:
        run = {str(i): {doc: float(20-j) for j, doc in enumerate(r['ranks'][method])} for i, r in enumerate(ranks['rows'])}
        scores = scorer.evaluate(run)
        assert set(scores) == set(labels)
        error = max(error, max(abs(scores[str(i)]['ndcg_cut_10'] - r['scores'][method]) for i, r in enumerate(rows)))
    assert error < 1e-12
    write_json(artifact(dataset, 'replay'), dict(queries=len(rows), policies=len(POLICIES), max_ndcg_error=error,
               rankings_sha256=ranks['sha256'], result_file_sha256=sha(artifact(dataset, 'results'))))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'score', 'grade', 'verify'))
    cli.add_argument('dataset', choices=('native', 'timeqa'))
    cli.add_argument('--root', default=ROOT, type=Path)
    args = cli.parse_args()
    work = args.root / 'experiments/year-conditioned-ranking-20261210'
    if args.stage == 'grade':
        grade(args.root, args.dataset)
    elif args.stage == 'verify':
        verify(args.dataset)
    else:
        (prepare if args.stage == 'prepare' else score)(args.root, args.dataset, work)
