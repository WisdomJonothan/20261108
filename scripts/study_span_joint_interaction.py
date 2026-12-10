"""Score fixed, disjoint document spans with four position-matched attention masks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_fixed_budget_nomination import z
from score_query_fusion_ce import atomic_packet
from study_ordered_window_evidence import (
    DATASETS, PUBLIC, ROOT, archives, components, digest, judgments, ndcg_at_k,
    paired_intervals, read_json, sha, write_json,
)
from eval_conditional_score_fusion import allocate


PREFIX = 'span_joint_interaction_20261211'
POLICIES = ('original', 'archived_max', 'constituent_max', 'joint', 'joint_plus_interaction')
VIEWS = ('joint', 'first', 'second', 'empty')
BATCH = 8


def artifact(dataset, kind):
    return PUBLIC / f'{dataset}_{PREFIX}_{kind}.json.gz'


def private(work, dataset, kind):
    return work / f'{dataset}-{kind}.private.json.gz'


def sources(root, dataset, shard):
    if dataset == 'native':
        work = root / f'experiments/native-crossfit-20261203/fold{shard}'
        return work / 'held-inputs.private.json.gz', root / 'data/track1_tempo'
    if dataset == 'bright':
        work = root / f'experiments/bright-full-pipeline-20261202/{shard}'
        return work / 'ce-inputs.private.json.gz', work / 'data/track1_tempo'
    work = root / 'experiments/probe-bge-confirmation-20261202/multihop_news'
    corpus = root / 'experiments/query-data-coverage-20261130/confirmation/multihop_news/data/track1_tempo'
    return work / 'ce-inputs.private.json.gz', corpus


def packed(tokenizer, query, chunks, indices, lengths):
    q = tokenizer(query, add_special_tokens=False)['input_ids']
    sep = tokenizer.eos_token_id
    left = [tokenizer.bos_token_id, *q, sep, sep]
    pairs = tokenizer([query, query], [chunks[i] for i in indices], truncation=False)['input_ids']
    for i, original in zip(indices, pairs, strict=True):
        assert original[:len(left)] == left and original[-1] == sep
        assert min(len(original), 510) == lengths[i]
    a, b = (original[len(left):-1] for original in pairs)
    return [*left, *a, sep, *b, sep], (len(left), len(left)+len(a)), (len(left)+len(a)+1, len(left)+len(a)+1+len(b))


def prepare(root, work, dataset):
    from transformers import AutoTokenizer
    from run_chunk_rerank import windows_of
    from train_ce import clean_query, compose_query, split_raw_query

    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(root / 'models/bge-reranker-v2-m3', local_files_only=True)
    by_corpus, records, provenance = defaultdict(list), [], {}
    for ref, raw, banks, assigned, shard in archives(root, dataset):
        bank = banks['tuned']
        inputs_path, corpus_root = sources(root, dataset, shard)
        queries = {(r['domain'], r['qid']): r for r in read_json(inputs_path)['rows']}
        provenance[str(shard)] = dict(retrieval=raw['sha256'], ranks=ref['sha256'], scores=bank['row_sha256'],
                                      checkpoint=bank['model_sha256'], inputs=sha(inputs_path))
        for rerank, retrieval, scores in zip(ref['rows'], raw['rows'], bank['rows'], strict=True):
            key = retrieval['domain'], retrieval['qid']
            assert key == (rerank['domain'], rerank['qid']) == (scores['domain'], scores['qid'])
            assert retrieval['docs'] == scores['docs']
            topic = queries[key]['query']
            assert digest(topic) == scores['query_sha256']
            if dataset == 'native':
                assert assigned[key][0] == shard
                pool, rank = retrieval['docs'], rerank['ranks']['tuned/fusion']
                dense = retrieval['dense']
                checkpoint = str(shard)
            elif dataset == 'bright':
                pool, rank = retrieval['pools']['frozen'], rerank['ranks']['frozen/tuned_fusion']
                dense = retrieval['dense']['frozen']
                checkpoint = 'canonical'
            else:
                pool, rank = retrieval['pools']['original'], rerank['ranks']['tuned']
                dense = retrieval['dense']
                checkpoint = 'canonical'
            index = {d: i for i, d in enumerate(retrieval['docs'])}
            selected = [index[d] for d in pool]
            ce = [scores['documents'][i] for i in selected]
            base = z(np.array([dense[i] for i in selected])) + z(np.array([d['score'] for d in ce]))
            order = np.argsort(-base, kind='stable')
            assert len(order) == 100 and [pool[i] for i in order] == rank
            choices = []
            for pos, i in enumerate(order[:20]):
                entry = ce[i]
                logits = np.array(entry['window_scores'])
                first = int(logits.argmax())
                other = np.flatnonzero(np.abs(np.arange(len(logits))-first) >= 2)
                if not len(other):
                    continue
                second = int(other[logits[other].argmax()])
                choices.append(dict(doc=pool[i], position=pos, base=float(base[i]), best=float(logits[first]),
                                    indices=sorted([first, second]), counts=entry['window_input_lengths']))
            row = dict(domain=key[0], qid=key[1], component=assigned.get(key,(None,None))[1], original=rank[:20],
                       model=checkpoint, model_sha256=bank['model_sha256'], candidates=choices if len(choices)>1 else [])
            records.append(row)
            if row['candidates']:
                title, body = split_raw_query(topic)
                query = compose_query(clean_query(title), clean_query(body), 'title', 256)
                query = tokenizer.decode(tokenizer(query, add_special_tokens=False, truncation=True, max_length=256)['input_ids'])
                by_corpus[corpus_root / scores['dataset'] / 'documents.jsonl'].append((row, query))

    for corpus_path, domain_rows in by_corpus.items():
        required = {d['doc'] for row, _ in domain_rows for d in row['candidates']}
        texts = {}
        with corpus_path.open(encoding='utf8') as stream:
            for line in stream:
                document = json.loads(line)
                if document['id'] in required:
                    texts[document['id']] = document['content']
                    if len(texts) == len(required):
                        break
        assert texts.keys() == required
        windows = {doc: windows_of(tokenizer, text, 250, 192) for doc, text in texts.items()}
        for row, query in domain_rows:
            for d in row['candidates']:
                chunks = windows[d['doc']]
                assert len(chunks) == len(d['counts'])
                d['ids'], *d['spans'] = packed(tokenizer, query, chunks, d['indices'], d.pop('counts'))
                assert d['spans'][0][1] < d['spans'][1][0] and len(d['ids']) < 8192
        print(dataset, corpus_path.parent.name, len(domain_rows), 'packed', flush=True)

    assert len(records) == dict(native=1211, bright=1384, multihop_news=42)[dataset]
    inputs_sha = digest(records)
    work.mkdir(parents=True, exist_ok=True)
    atomic_packet(private(work, dataset, 'inputs'), dict(rows=records, input_sha256=inputs_sha, pad=tokenizer.pad_token_id))
    public = [dict(domain=r['domain'], qid=r['qid'], original=r['original'], model=r['model'],
                   docs=[{k: d[k] for k in ('doc','position','indices','spans')} |
                         dict(tokens=len(d['ids']), ids_sha256=digest(d['ids'])) for d in r['candidates']]) for r in records]
    write_json(artifact(dataset,'inputs'), dict(rows=public, input_sha256=inputs_sha, sources=provenance,
               queries=len(public), active=sum(bool(r['docs']) for r in public), docs=sum(len(r['docs']) for r in public),
               seconds=perf_counter()-start))


def encode_batch(documents, pad, view, torch):
    max_len = max(len(d['ids']) for d in documents)
    ids = [d['ids'] + [pad]*(max_len-len(d['ids'])) for d in documents]
    mask = np.zeros((len(documents), max_len), dtype=np.int64)
    for i, d in enumerate(documents):
        mask[i, :len(d['ids'])] = 1
        for j, (begin, end) in enumerate(d['spans']):
            if view == 'empty' or view == VIEWS[2-j]:
                mask[i, begin:end] = 0
    return torch.tensor(ids, device='cuda'), torch.from_numpy(mask).to('cuda')


def load_checkpoint(root, model_key, wanted):
    import torch
    from transformers import AutoModelForSequenceClassification
    from crossfit_snapshot import restore_snapshot

    base = root / 'models/bge-reranker-v2-m3'
    if model_key == 'canonical':
        path = root / 'results/ce_ft/v2m3_pool8_e2/best'
        assert sha(path/'model.safetensors') == wanted
        return AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float16, local_files_only=True).to('cuda').eval()
    model = AutoModelForSequenceClassification.from_pretrained(base, dtype=torch.bfloat16, local_files_only=True)
    snapshot = root / f'experiments/native-crossfit-20261203/fold{model_key}/results/ce_ft/crossfit/epoch1-trainable.safetensors'
    proof = restore_snapshot(model, sha(base/'model.safetensors'), snapshot)
    assert proof['full_state_sha256'] == wanted
    return model.to(device='cuda', dtype=torch.float16).eval()


def policy_ranks(row, logits):
    original = row['original']
    choices = row['candidates']
    if not choices:
        return {policy: original[:10] for policy in POLICIES}
    assert len(choices) == len(logits)
    joint, first, second, empty = np.asarray(logits, dtype=float).T
    fused = z(np.array([d['base'] for d in choices]))
    joint_z = z(joint)
    signals = [z(np.array([d['best'] for d in choices])), z(np.maximum(first, second)), joint_z,
               (joint_z + z(joint-first-second+empty))/2]
    result = {'original': original[:10]}
    for policy, signal in zip(POLICIES[1:], signals, strict=True):
        order = np.argsort(-(fused + signal), kind='stable')
        prediction = original.copy()
        for at, selected in zip(choices, order, strict=True):
            prediction[at['position']] = choices[selected]['doc']
        assert set(prediction) == set(original)
        result[policy] = prediction[:10]
    return result


def score(root, work, dataset):
    import torch
    from transformers import __version__ as transformers_version

    start = perf_counter()
    packet = read_json(private(work,dataset,'inputs'))
    manifest = read_json(artifact(dataset,'inputs'))
    rows = packet['rows']
    assert digest(rows) == packet['input_sha256'] == manifest['input_sha256']
    pad = packet['pad']
    torch.set_num_threads(4)
    costs, result = {}, {}
    for model_key in sorted({r['model'] for r in rows}):
        route = [row for row in rows if row['model'] == model_key]
        wanted = {r['model_sha256'] for r in route}
        assert len(wanted) == 1
        checkpoint = private(work,dataset,f'scored-{model_key}')
        if checkpoint.exists():
            previous = read_json(checkpoint)
            assert previous['input_sha256'] == packet['input_sha256'] and previous['model_sha256'] == next(iter(wanted))
            assert previous['rows_sha256'] == digest(previous['rows'])
            result.update({(r['domain'], r['qid']): r for r in previous['rows']})
            costs[model_key] = previous['cost']
            continue
        tick = perf_counter()
        model = load_checkpoint(root, model_key, next(iter(wanted)))
        torch.cuda.synchronize()
        load_seconds = perf_counter()-tick
        documents = [d for r in route for d in r['candidates']]
        per_view = {v: dict(seconds=0., visible_tokens=0, padded_slots=0, batches=0, inputs=0) for v in VIEWS}
        mask_error = 0.
        scoring = np.empty((len(documents), len(VIEWS)))
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            if documents:
                ids, mask = encode_batch(documents[:BATCH], pad, 'first', torch)
                output = model(input_ids=ids, attention_mask=mask).logits
                substitute = ids.masked_fill((mask == 0) & (ids != pad), 17)
                masked = model(input_ids=substitute, attention_mask=mask).logits
                mask_error = float((output-masked).abs().max())
                assert mask_error < .03, mask_error
            for first in range(0,len(documents),BATCH):
                batch = documents[first:first+BATCH]
                for j, view in enumerate(VIEWS):
                    t = perf_counter()
                    ids, mask = encode_batch(batch, pad, view, torch)
                    output = model(input_ids=ids, attention_mask=mask).logits.flatten().float().cpu().numpy()
                    scoring[first:first+len(batch), j] = output
                    visible = int(mask.sum().item())
                    entry = per_view[view]
                    entry['seconds'] += perf_counter()-t
                    entry['visible_tokens'] += visible
                    entry['padded_slots'] += ids.numel()
                    entry['batches'] += 1
                    entry['inputs'] += len(batch)
                if first % (BATCH*100) == 0:
                    print(dataset, model_key, 'documents', first+len(batch), '/', len(documents), flush=True)
        cost = dict(per_view=per_view, mask_check_error=mask_error, load_seconds=load_seconds, queries=len(route),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    device=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers_version)
        costs[model_key] = cost
        predicted = []
        offset = 0
        for row in route:
            size = len(row['candidates'])
            views = scoring[offset:offset+size].tolist()
            offset += size
            ranks = policy_ranks(row, views)
            item = {k: row[k] for k in ('domain','qid','component')} | dict(ranks=ranks, view_logits=views)
            predicted.append(item)
            result[row['domain'], row['qid']] = item
        assert offset == len(scoring)
        atomic_packet(checkpoint, dict(rows=predicted, rows_sha256=digest(predicted), input_sha256=packet['input_sha256'],
                                       model_sha256=next(iter(wanted)), cost=cost))
        del model
        torch.cuda.empty_cache()
    ordered = [result[r['domain'], r['qid']] for r in rows]
    write_json(artifact(dataset,'ranking'), dict(rows=ordered, sha256=digest(ordered), input_sha256=packet['input_sha256'],
               costs=costs, process_seconds=perf_counter()-start, views=VIEWS, batch=BATCH))
    print(dataset, len(ordered), 'rankings ready', flush=True)


def audit_predictions(manifest, packet):
    """Verify ranking containment and counters from the public, text-free input ledger."""
    assert packet['input_sha256'] == manifest['input_sha256'] and packet['views'] == list(VIEWS)
    documents = defaultdict(list)
    for request, result in zip(manifest['rows'], packet['rows'], strict=True):
        assert (request['domain'], request['qid']) == (result['domain'], result['qid'])
        assert result['ranks']['original'] == request['original'][:10]
        assert len(result['view_logits']) == len(request['docs'])
        eligible = {d['position'] for d in request['docs']}
        movable = {d['doc'] for d in request['docs']}
        assert len(movable) == len(eligible) == len(request['docs'])
        for ranked in result['ranks'].values():
            assert len(ranked) == len(set(ranked)) == 10
            for pos, doc in enumerate(ranked):
                assert doc in movable if pos in eligible else doc == request['original'][pos]
        documents[request['model']].extend(request['docs'])

    for model, docs in documents.items():
        whole = sum(d['tokens'] for d in docs)
        first, second = (sum(d['spans'][i][1] - d['spans'][i][0] for d in docs) for i in range(2))
        batches = [docs[i:i + packet['batch']] for i in range(0, len(docs), packet['batch'])]
        padded = sum(len(batch) * max(d['tokens'] for d in batch) for batch in batches)
        cost = packet['costs'][model]['per_view']
        for view, visible in zip(VIEWS, (whole, whole-second, whole-first, whole-first-second), strict=True):
            assert cost[view]['visible_tokens'] == visible
            assert cost[view]['padded_slots'] == padded
            assert cost[view]['inputs'] == len(docs) and cost[view]['batches'] == len(batches)
    return dict(rankings=len(packet['rows'])*len(POLICIES), checked_view_counts=len(documents)*len(VIEWS))


def grade_native_steps(rows):
    source = PUBLIC / 'native_minimum_evidence_inventory_20261203.json.gz'
    packet = read_json(source)
    inventory = packet['rows']
    assert packet['rows_sha256'] == digest(inventory)
    assert len(inventory) == 1121 and sum(len(r['steps']) for r in inventory) == 2762
    steps_by_query = {(r['domain'], r['qid']): r for r in inventory}
    outcomes = []
    for row in rows:
        key = row['domain'], row['qid']
        if key not in steps_by_query:
            continue
        annotated = steps_by_query[key]
        assert annotated['component'] == row['component']
        steps = [set(ids) for ids in annotated['steps']]
        assert set.union(*steps) <= set(row['positive_ids'])
        views = {}
        for policy, ranks in row['ranks'].items():
            head = set(ranks)
            views[policy] = {i for i, step in enumerate(steps) if head & step}
        rates = [len(views[p])/len(steps) for p in POLICIES]
        full = [len(views[p]) == len(steps) for p in POLICIES]
        changes = {p: [len(views['joint'] - views[p]), len(views[p] - views['joint'])]
                   for p in ('original', 'constituent_max')}
        outcomes.append(dict(domain=key[0], qid=key[1], component=row['component'], minimum=annotated['corpus']['minimum'],
                             steps=len(steps), coverage=rates, completion=full, joint_added_and_lost=changes))
    multiple = [r for r in outcomes if r['minimum'] > 1]
    assert len(outcomes) == 1121 and len(multiple) == 584
    report = {}
    for name, subset in (('all_annotated', outcomes), ('multiple_documents_required', multiple)):
        domains = sorted({r['domain'] for r in subset})
        strata = [np.array([i for i,r in enumerate(subset) if r['domain'] == d]) for d in domains]
        measures = {}
        for metric in ('coverage', 'completion'):
            values = np.array([r[metric] for r in subset], dtype=float)
            means = np.mean([values[i].mean(0) for i in strata], axis=0)
            columns = ('original', 'constituent_max')
            differences = np.column_stack([values[:,3]-values[:,POLICIES.index(p)] for p in columns])
            measures[metric] = dict(macro=dict(zip(POLICIES,means.tolist(),strict=True)),
                paired=paired_intervals(subset,strata,differences,domains,columns,[r['component'] for r in subset]))
        report[name] = dict(queries=len(subset), domains=domains, measures=measures)
    return dict(rows=outcomes, cohorts=report, inventory_sha256=sha(source))


def grade(root, _work, dataset):
    import pytrec_eval

    packet = read_json(artifact(dataset,'ranking'))
    assert digest(packet['rows']) == packet['sha256']
    audit = audit_predictions(read_json(artifact(dataset,'inputs')), packet)
    rows = packet['rows']
    gold, meta, _ = judgments(root,dataset,rows)
    for r in rows:
        key = (r['domain'], r['qid'])
        metadata = meta.get(key, {})
        r['positive_ids'] = sorted(gold[key])
        r['corpus_sha256'] = metadata.get('corpus_sha256', key[0])
        r['overlap'] = bool(metadata.get('native_exact_overlap') or metadata.get('lexical_source_overlap'))
        r['scores'] = [ndcg_at_k(r['ranks'][p], gold[key]) for p in POLICIES]
        r['joint_parts'] = allocate(r['ranks']['original'], r['ranks']['joint'], gold[key])
        assert abs(sum(r['joint_parts']) - (r['scores'][3]-r['scores'][0])) < 1e-12
    scorer = pytrec_eval.RelevanceEvaluator({str(i):dict.fromkeys(r['positive_ids'],1) for i,r in enumerate(rows)}, {'ndcg_cut.10'})
    for j, policy in enumerate(POLICIES):
        run = {str(i):{d:float(10-k) for k,d in enumerate(r['ranks'][policy])} for i,r in enumerate(rows)}
        replay = scorer.evaluate(run)
        assert len(replay) == len(rows)
        assert max(abs(replay[str(i)]['ndcg_cut_10']-r['scores'][j]) for i,r in enumerate(rows)) < 1e-12
    cohorts = {'all': rows}
    if dataset == 'bright':
        cohorts['without_known_overlap'] = [r for r in rows if not r['overlap']]
        assert len(cohorts['without_known_overlap']) == 1377
    out = {}
    for name, selected in cohorts.items():
        domains = sorted({r['domain'] for r in selected})
        strata = [np.array([i for i,r in enumerate(selected) if r['domain'] == d]) for d in domains]
        cluster = [r['component'] for r in selected] if dataset == 'native' else components(selected)
        values = np.array([r['scores'] for r in selected])
        pairs = [(3, 0), (3, 1), (3, 2), (4, 3), (4, 0)]
        names = [f'{POLICIES[a]}_minus_{POLICIES[b]}' for a,b in pairs]
        differences = np.column_stack([values[:,a]-values[:,b] for a,b in pairs])
        out[name] = dict(queries=len(selected), macro=dict(zip(POLICIES,np.mean([values[i].mean(0) for i in strata],axis=0).tolist(),strict=True)),
                         membership_and_order=np.mean([np.mean([selected[i]['joint_parts'] for i in g],axis=0) for g in strata],axis=0).tolist(),
                         paired=paired_intervals(selected,strata,differences,domains,names,cluster))
    evidence = grade_native_steps(rows) if dataset == 'native' else None
    for r in rows:
        r.pop('ranks')
        r.pop('view_logits')
    write_json(artifact(dataset,'results'), dict(rows=rows, queries=len(rows), policies=POLICIES, cohorts=out,
               ranking_sha256=packet['sha256'], independent_checks=len(rows)*len(POLICIES), audit=audit,
               step_coverage=evidence))
    print(dataset,out['all']['macro'],flush=True)


if __name__ == '__main__':
    actions = {'prepare':prepare, 'score':score, 'grade':grade}
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=actions)
    cli.add_argument('dataset',choices=DATASETS)
    cli.add_argument('--root',type=Path,default=ROOT)
    args = cli.parse_args()
    actions[args.stage](args.root,args.root/'experiments/span-joint-20261211',args.dataset)
