"""Use authored requirements only to diagnose evidence localization."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import passages, terms
from coverage_cf_bound import read_steps
from replay_independent_evidence_tail import digest, infer, key, prepare, qrels, read, write


LAYOUTS = ('archived_excerpt', 'whole_question_window', 'step_window')


def step_instructions(path):
    with path.open(encoding='utf-8') as stream:
        return {r['id']: {step['step_id'].rsplit('_step', 1)[1]: step['step_instruction']
                          for step in r['steps']}
                for line in stream for r in (json.loads(line),)}


def select(rows, data):
    grouped = defaultdict(list)
    for row in rows:
        if len(row['docs']) > 10:
            grouped[row['domain']].append(row)
    gold = qrels(data, rows)
    cases = []
    for domain, candidates in sorted(grouped.items()):
        root = data/domain
        judgments = read_steps(root/'qrels_steps_train.txt')
        requirements = step_instructions(root/'steps_train.jsonl')
        selected = []
        for row in candidates:
            qid = row['qid']
            positive = gold[key(row)]
            if row['current'][9] in positive:
                continue
            for step, supporters in judgments.get(qid, {}).items():
                usable = supporters & positive & set(row['docs'][10:])
                if usable and supporters.isdisjoint(row['current']):
                    request = requirements[qid][step]
                    selected.append((row, step, request, usable))
        if not selected:
            continue
        corpus = read_documents(root/'documents.jsonl',
                                {d for row, _, _, _ in selected for d in row['docs']})
        for row, step, request, usable in selected:
            required = terms(request)
            closest = max(range(1, len(row['views'])),
                          key=lambda i: len(required & terms(row['views'][i])) /
                          max(1, len(required | terms(row['views'][i]))))
            excerpts = [row['excerpts']]
            for vocabulary in (terms(row['query']), required):
                excerpts.append([passages(corpus[d], vocabulary)[0] for d in row['docs']])
            prompts = [{'size': row['size'], 'docs': row['docs'], 'excerpts': texts,
                        'views': [f'Focal request: {request}'], 'focus_only': True}
                       for texts in excerpts]
            cases.append({'domain': domain, 'qid': row['qid'], 'size': row['size'], 'step': step,
                          'docs': row['docs'], 'supports': sorted(usable), 'nearest_view': closest,
                          'prompts': prompts})
    return cases


def check(case, scores, counts):
    assert len(case['docs']) == len(scores)
    # Use the original archived order for ties in both ranking tasks.
    winner = max(range(10, len(scores)), key=scores.__getitem__)
    supported = case['docs'][winner] in case['supports']
    counts.update(cases=1, top_offer_is_supporter=int(supported),
                  correct_offer_beats_rank10=int(supported and scores[winner] > scores[9]),
                  correct_offer_beats_head=int(supported and scores[winner] > max(scores[:9])),
                  correct_offer_beats_all=int(supported and scores[winner] > max(scores[:10])),
                  correct_offer_blocked_by_head=int(supported and scores[9] < scores[winner] <= max(scores[:9])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive-dir', 'reserve-offers', 'checkpoint', 'data', 'ranks', 'scores', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    ranked = read(args.ranks)
    if digest(ranked['rows']) != ranked['rank_sha256']:
        raise ValueError('Rank fingerprint differs from the frozen artifact')
    bank = read(args.scores)
    rows, sources = prepare(args.archive_dir, args.reserve_offers)
    if digest(rows) != ranked['input_sha256'] or bank['input_sha256'] != ranked['input_sha256']:
        raise ValueError('Rank, score and diagnostic inputs differ')
    start = time.perf_counter()
    cases = select(rows, args.data)
    chosen_seconds = time.perf_counter()-start
    print(f'Selected {len(cases)} annotated steps in {chosen_seconds:.1f}s.', flush=True)
    prompts = [p for case in cases for p in case['prompts']]
    scores, cost = infer(prompts, args.checkpoint, 24, 640)
    by_question = {key(r): r['margins'] for r in bank['rows']}
    stats = defaultdict(lambda: defaultdict(Counter))
    sequences = []
    for i, case in enumerate(cases):
        cached = by_question[key(case)]
        methods = {'cached_whole': cached[0], 'cached_literal': cached[case['nearest_view']]}
        methods.update({mode: scores[i*len(LAYOUTS)+j][0] for j, mode in enumerate(LAYOUTS)})
        for arm, outputs in methods.items():
            check(case, outputs, stats['all'][arm])
            check(case, outputs, stats[case['size']][arm])
        sequences.append({k: v for k, v in case.items() if k != 'prompts'} | {'margins': methods})
    # infer counts each independently scored layout as a row. This audit's
    # accounting also reports the underlying number of requirements and queries.
    result = {'steps': len(cases), 'queries': len({key(c) for c in cases}),
              'rank_sha256': ranked['rank_sha256'], 'sources_sha256': sources,
              'diagnostic_inputs_sha256': digest(cases), 'selection_seconds': chosen_seconds,
              'cost_per_layout_record': cost, 'results': stats}
    write(args.output, result)
    write(args.output.with_suffix('.private.json.gz'), sequences)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
