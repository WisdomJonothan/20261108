"""Match original MuSiQue evidence to two independently requested roles."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import log
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from coverage_cf_bound import ndcg10
from eval_evidence_preview_routing import bootstrap, digest, group_by, read, swap, write
from lib_reteco import read_jsonl


TERM = re.compile(r'\w+')
STATE = ('Neither request is answered by this passage.',
         'Only request A is answered by this passage.',
         'Only request B is answered by this passage.',
         'Both requests are answered by this passage.')
ARMS = ('base', 'independent', 'joint', 'independent_guard', 'joint_guard')
WIDTH = 118


def terms(text):
    return [w for w in TERM.findall(text.casefold()) if len(w) > 1 and w not in ENGLISH_STOP_WORDS]


def excerpt(text, vocabulary):
    words = text.split()
    starts = sorted(set(range(0, max(1, len(words) - WIDTH + 1), 54)) | {max(0, len(words) - WIDTH)})
    segments = [' '.join(words[s:s + WIDTH]) for s in starts]
    return max(segments, key=lambda s: len(vocabulary.intersection(terms(s))))


def bm25(paras, queries):
    bags = {p['idx']: Counter(terms(p['title'] + ' ' + p['paragraph_text'])) for p in paras}
    lengths = {k: sum(b.values()) for k, b in bags.items()}
    avg = max(mean(lengths.values()), 1)
    df = Counter(t for b in bags.values() for t in b)
    n = len(bags)
    def calc(bag, length, words):
        size = 1.2 * (.25 + .75 * length / avg)
        return sum(log(1 + (n - df[t] + .5) / (df[t] + .5)) * 2.2 * bag[t] / (bag[t] + size)
                   for t in words if bag[t])
    return {i: [calc(bag, lengths[i], set(terms(q))) for q in queries] for i, bag in bags.items()}


def find_ids(value, valid, ids):
    if isinstance(value, str):
        if value in valid:
            ids.add(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            find_ids(k, valid, ids)
            find_ids(v, valid, ids)
    elif isinstance(value, list):
        for x in value:
            find_ids(x, valid, ids)


def source_hash(paragraph):
    return digest([paragraph['title'], paragraph['paragraph_text']])


def roots(item):
    return [d for d in item['question_decomposition'] if not re.search(r'#\d+', d['question'])]


def prepare(args):
    started = perf_counter()
    bank = {r['id']: r for r in read_jsonl(args.source)}
    prior = {r['id']: r for r in read_jsonl(args.prior_source)} if args.prior_source else bank
    exposed = set()
    for p in args.previous:
        find_ids(read(p), prior.keys(), exposed)
    if len(exposed) < 192:
        raise ValueError('Prior external evidence archive incomplete')
    used = {source_hash(p) for id in exposed for p in prior[id]['paragraphs'] if p['is_supporting']}
    initial_hash = digest(sorted(used))
    seen_pairs, counts = set(), Counter()
    rows, gold = [], []
    for id in sorted(bank, key=lambda x: digest(['joint-role-v1', x])):
        q = bank[id]
        labels = roots(q)
        group = len(q['question_decomposition'])
        if id in exposed or group not in (3, 4) or counts[group] >= 90 or not q['answerable'] or len(labels) != 2:
            continue
        pair = tuple(sorted(x['id'] for x in labels))
        ps = {p['idx']: p for p in q['paragraphs']}
        refs = [x['paragraph_support_idx'] for x in labels]
        if len(ps) != 20 or len(set(refs)) != 2 or pair in seen_pairs or not all(ps[x]['is_supporting'] for x in refs):
            continue
        hashes = {source_hash(ps[i]) for i in refs}
        if len(hashes) != 2 or hashes & used:
            continue
        asks = [x['question'] for x in labels]
        if any(not ask.strip() or len(ask.split()) > 60 for ask in asks):
            continue
        score = bm25(q['paragraphs'], asks)
        order = sorted(ps, key=lambda i: (-sum(score[i]), i))
        picked = list(dict.fromkeys(order[:4] + sorted(refs)))
        vocab = set(terms(' '.join(asks)))
        rows.append({'qid': id, 'group': f'{group}-hop', 'requests': asks, 'base': order,
                     'documents': [{'id': i, 'title': ps[i]['title'], 'text': excerpt(ps[i]['paragraph_text'], vocab),
                                    'lexical': score[i]} for i in picked]})
        gold.append({'qid': id, 'support': refs, 'source_hashes': [source_hash(ps[i]) for i in refs]})
        counts[group] += 1
        used.update(hashes)
        seen_pairs.add(pair)
    if set(counts) != {3, 4} or min(counts.values()) < 30:
        raise ValueError(f'Too few eligible author-labeled topics: {counts}')
    fp = digest(rows)
    write(args.labels, {'key_sha256': fp, 'labels_sha256': digest(gold), 'rows': gold})
    print('MuSiQue fresh groups', dict(counts), 'excluded previous IDs', len(exposed), 'input hash', fp, flush=True)
    source_digest = sha256()
    with args.source.open('rb') as input_file:
        for block in iter(lambda: input_file.read(1024**2), b''):
            source_digest.update(block)
    return {'input_sha256': fp, 'source_sha256': source_digest.hexdigest(), 'prior_ids': sorted(exposed),
            'prior_source_hash_digest': initial_hash,
            'preparation_seconds': perf_counter() - started, 'rows': rows}


def prompt_bank(row, doc, arm):
    header = (f"Request A: {row['requests'][0]}\nRequest B: {row['requests'][1]}\n\n"
              f"Source title: {doc['title']}\nSource text: {doc['text']}\n\n")
    rule = ('Count a request only when the source provides direct evidence for its requested entity and relationship. '
            'Shared topic or words alone are not evidence. Choose the option number.\n')
    if arm == 'joint':
        orders = [[(j + shift) % 4 for j in range(4)] for shift in range(4)]
        prompts = [header + 'Which request or requests does the source answer? ' + rule +
                   '\n'.join(f'{j}. {STATE[k]}' for j, k in enumerate(order)) for order in orders]
    else:
        orders = [[0, 1], [1, 0]] * 2
        prompts = []
        for focus in ('A', 'B'):
            labels = (f'No direct evidence for request {focus}.', f'Direct evidence for request {focus}.')
            prompts += [header + f'Assess request {focus}. ' + rule +
                        '\n'.join(f'{j}. {labels[k]}' for j, k in enumerate(order)) for order in orders[:2]]
    return prompts, orders


def aligned(raw, orders):
    logits = np.mean([[float(line[order.index(i)]) for i in range(len(order))]
                      for line, order in zip(raw, orders)], axis=0)
    w = np.exp(logits - logits.max())
    return (w / w.sum()).tolist()


def posterior(raw, orders, arm):
    if arm == 'joint':
        return aligned(raw, orders)
    a = aligned(raw[:2], orders[:2])[1]
    b = aligned(raw[2:], orders[2:])[1]
    return [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]


def change(base, probs, guard):
    p = {d: marginals(probs[d]) for d in base[:4]}
    modal = {d: int(np.argmax(probs[d])) for d in base[:4]}
    a, incumbent = base[:2]
    fixed = modal[a] | modal[incumbent]
    best, gain = 1, 0.
    for i in (2, 3):
        candidate = base[i]
        if guard and (fixed & (modal[a] | modal[candidate])) != fixed:
            continue
        improvement = sum((1 - p0) * (p1 - p2) for p0, p1, p2 in zip(p[a], p[candidate], p[incumbent]))
        if improvement > gain + 1.e-12:
            best, gain = i, improvement
    return swap(base, 1, best) if best > 1 else base


def marginals(v):
    return [v[1] + v[3], v[2] + v[3]]


def score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    packet = read(args.prepared)
    if digest(packet['rows']) != packet['input_sha256']:
        raise ValueError('Frozen input changed')
    torch.set_num_threads(2)
    start = perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - start
    codes = [tok.encode(str(i), add_special_tokens=False) for i in range(4)]
    if any(len(x) != 1 for x in codes):
        raise ValueError('Unexpected option tokenization')
    ids = [x[0] for x in codes]

    def run(rows, documents, arm):
        output, tokens, forwards, peak, elapsed = [], 0, 0, 0., 0.
        for block in range(0, len(documents), 2):
            chunk = documents[block:block + 2]
            built = [prompt_bank(rows, d, arm) for d in chunk]
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            texts = [tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                             add_generation_prompt=True) + 'Decision: '
                     for prompts, _ in built for prompt in prompts]
            x = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt')
            tokens += int(x['attention_mask'].sum())
            with torch.inference_mode():
                raw = model(**x.to('cuda'), use_cache=False, logits_to_keep=1).logits[:, -1, ids].float().cpu().numpy()
            torch.cuda.synchronize()
            elapsed += perf_counter() - start
            peak = max(peak, torch.cuda.max_memory_allocated() / 2**20)
            forwards += 1
            output.extend(posterior(raw[i * 4:(i + 1) * 4], order, arm) for i, (_, order) in enumerate(built))
        return {d['id']: p for d, p in zip(documents, output)}, {'inputs': len(documents) * 4, 'forwards': forwards,
                'tokens': tokens, 'seconds': elapsed, 'peak_mib': peak}

    results = []
    for row in packet['rows']:
        documents, base = row['documents'], row['base']
        if [d['id'] for d in documents[:4]] != base[:4]:
            raise ValueError('Scoring partition changed')
        ranks, probabilities, costs = {'base': base}, {}, {}
        for arm in ('independent', 'joint'):
            core, core_work = run(row, documents[:4], arm)
            extra, extra_work = run(row, documents[4:], arm)
            ranks[arm] = change(base, core, False)
            ranks[arm + '_guard'] = change(base, core, True)
            probabilities[arm] = {str(k): p for k, p in (core | extra).items()}
            costs[arm] = {'ranking': core_work, 'diagnostic_extra': extra_work}
        results.append({k: row[k] for k in ('qid', 'group')} | {'rankings': ranks, 'probabilities': probabilities,
                       'source': {str(d['id']): {'sha256': digest([d['title'], d['text']]), 'lexical': d['lexical']}
                                  for d in documents}, 'costs': costs})
        if len(results) % 20 == 0:
            print('Natural role pair queries scored', len(results), '/', len(packet['rows']), flush=True)
    return {k: v for k, v in packet.items() if k != 'rows'} | {'predictions_sha256': digest(results), 'rows': results,
                'gpu': torch.cuda.get_device_name(), 'model': args.model.name, 'load_seconds': load_seconds}


def evaluate(args):
    saved, labels = read(args.scores), read(args.labels)
    if (digest(saved['rows']) != saved['predictions_sha256'] or labels['key_sha256'] != saved['input_sha256'] or
            digest(labels['rows']) != labels['labels_sha256']):
        raise ValueError('Locked external inputs or outputs changed')
    gold = {r['qid']: r for r in labels['rows']}
    if len(gold) != len(saved['rows']) or set(gold) != {r['qid'] for r in saved['rows']}:
        raise ValueError('Different scoring population')
    for r in saved['rows']:
        reference = gold[r['qid']]
        a, b = map(str, reference['support'])
        matrix = {arm: [marginals(r['probabilities'][arm][d]) for d in (a, b)] for arm in ('independent', 'joint')}
        matrix['lexical'] = [r['source'][d]['lexical'] for d in (a, b)]
        assignment = {}
        for arm, (pa, pb) in matrix.items():
            x, y = pa[0] - pb[0], pb[1] - pa[1]
            assignment[arm] = {'both': int(x > 0 and y > 0), 'pair_sum': int(x + y > 0),
                               'per_role': (int(x > 0) + int(y > 0)) / 2, 'tie': int(abs(x + y) < 1.e-12)}
        relevance = set(reference['support'])
        old = relevance.intersection(r['rankings']['base'][:2])
        ranks = {}
        for arm, order in r['rankings'].items():
            hit = relevance.intersection(order[:2])
            ranks[arm] = {'ndcg10': ndcg10(order, relevance), 'found_one': int(bool(hit)), 'complete': int(len(hit) == 2),
                          'added': len(hit - old), 'lost': len(old - hit)}
        r.update(support=reference['support'], labeled_source_hashes=reference['source_hashes'],
                 matrices=matrix, assignment=assignment, grades=ranks)
    groups = group_by(saved['rows'])
    ass = {arm: {k: mean(mean(r['assignment'][arm][k] for r in batch) for batch in groups.values())
                 for k in ('both', 'pair_sum', 'per_role', 'tie')} for arm in ('independent', 'joint', 'lexical')}
    ranking = {arm: {k: mean(mean(r['grades'][arm][k] for r in batch) for batch in groups.values())
                     for k in ('ndcg10', 'found_one', 'complete', 'added', 'lost')} for arm in ARMS}
    ass_delta = bootstrap({g: [r['assignment']['joint']['both'] - r['assignment']['independent']['both'] for r in b]
                           for g, b in groups.items()})
    rank_delta = {f'{a}_minus_{ref}': {m: bootstrap({g: [r['grades'][a][m] - r['grades'][ref][m] for r in b]
                                                    for g, b in groups.items()}) for m in ('ndcg10', 'complete')}
                  for a, ref in (('joint_guard', 'independent'), ('joint_guard', 'joint'),
                                 ('joint_guard', 'base'), ('joint', 'independent'), ('independent_guard', 'independent'))}
    cost = {}
    for arm in ('independent', 'joint'):
        cost[arm] = {}
        for stage in ('ranking', 'diagnostic_extra'):
            xs = [r['costs'][arm][stage] for r in saved['rows']]
            cost[arm][stage] = {k: mean(x[k] for x in xs) for k in ('inputs', 'forwards', 'tokens', 'seconds')} | {
                'peak_mib': max(x['peak_mib'] for x in xs)}
    passing = ass_delta['ci95'][0] > 0 and rank_delta['joint_guard_minus_independent']['ndcg10']['ci95'][0] > 0
    print('Support assignment', ass, 'joint effect', ass_delta, flush=True)
    print('Rankings', ranking, 'primary', rank_delta['joint_guard_minus_independent'], 'gate', passing, flush=True)
    return saved | {'labels_sha256': labels['labels_sha256'], 'groups': {g: len(xs) for g, xs in groups.items()},
                    'assignment_summary': ass, 'assignment_joint_minus_independent': ass_delta,
                    'rank_summary': ranking, 'rank_effects': rank_delta, 'cost_per_query': cost, 'passes': passing}


def lexical_audit(args):
    prepared, evaluated = read(args.prepared), read(args.scores)
    if digest(prepared['rows']) != evaluated['input_sha256']:
        raise ValueError('The original external inputs changed')
    eligible = {r['qid']: r for r in prepared['rows']}
    targets = {r['qid']: r for r in evaluated['rows']}
    rows = []
    with args.source.open(encoding='utf-8') as stream:
        for line in stream:
            source = json.loads(line)
            q = source['id']
            if q not in eligible:
                continue
            row = eligible[q]
            reference = targets[q]['support']
            terms_needed = set(terms(' '.join(row['requests'])))
            text = [p | {'paragraph_text': excerpt(p['paragraph_text'], terms_needed)} for p in source['paragraphs']]
            controls = {'same_excerpt': text, 'title_only': [p | {'paragraph_text': ''} for p in text],
                        'body_only': [p | {'title': ''} for p in text]}
            scores = {}
            for k, docs in controls.items():
                value = bm25(docs, row['requests'])
                a, b = (value[d] for d in reference)
                x, y = a[0] - b[0], b[1] - a[1]
                scores[k] = {'both': int(x > 0 and y > 0), 'pair_sum': int(x + y > 0)}
            gold = set(reference)
            base = row['base']
            alternatives = [base, swap(base, 1, 2), swap(base, 1, 3)]
            rows.append({'qid': q, 'group': row['group'], 'scores': scores,
                         'top_four_sources': len(gold.intersection(base[:4])),
                         'oracle_ndcg10': max(ndcg10(rank, gold) for rank in alternatives),
                         'oracle_complete_at_two': int(any(gold.issubset(rank[:2]) for rank in alternatives))})
    if len(rows) != len(eligible) or {r['qid'] for r in rows} != eligible.keys():
        raise ValueError('Lexical diagnostic population changed')
    groups = group_by(rows)
    summary = {a: {k: mean(mean(r['scores'][a][k] for r in batch) for batch in groups.values()) for k in ('both', 'pair_sum')}
               for a in ('same_excerpt', 'title_only', 'body_only')}
    oracle = {k: mean(mean(r[k] for r in batch) for batch in groups.values())
              for k in ('oracle_ndcg10', 'oracle_complete_at_two')}
    print('Lexical information controls', summary, 'same-action oracle', oracle, flush=True)
    return {'input_sha256': evaluated['input_sha256'], 'summary': summary, 'oracle': oracle, 'rows': rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage', required=True)
    prep, scorer, grader, audit = (sub.add_parser(k) for k in ('prepare', 'score', 'evaluate', 'lexical-audit'))
    prep.add_argument('--previous', nargs='+', type=Path, required=True)
    prep.add_argument('--prior-source', type=Path)
    for s, fields in ((prep, ('source', 'labels')), (scorer, ('prepared', 'model')), (grader, ('scores', 'labels')),
                      (audit, ('source', 'prepared', 'scores'))):
        for name in (*fields, 'output'):
            s.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or (args.stage == 'prepare' and args.labels.exists()):
        p.error('Use a fresh output path')
    write(args.output, {'prepare': prepare, 'score': score, 'evaluate': evaluate, 'lexical-audit': lexical_audit}[args.stage](args))


if __name__ == '__main__':
    main()
