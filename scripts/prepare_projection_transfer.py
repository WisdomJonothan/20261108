"""Reserve new multi-evidence and temporal transfer questions before inference."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import prepare_head_release_transfer as reserve


DESIGN = {
    'musique': (256, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (136, 32, ('temporal_query',), 609, 'news-queries.json'),
}
BUDGET_DESIGN = {
    'musique': (288, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (168, 32, ('temporal_query',), 609, 'news-queries.json'),
}
GUARD_DESIGN = {
    'musique': (320, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (200, 32, ('temporal_query',), 609, 'news-queries.json'),
}
STABILITY_DESIGN = {
    'musique': (352, 32, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (232, 32, ('temporal_query',), 609, 'news-queries.json'),
}
COVERAGE_DESIGN = {
    'musique': (385, 16, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (264, 32, ('temporal_query',), 609, 'news-queries.json'),
}


def prepare_unique_stability(args, remaining, design=STABILITY_DESIGN):
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous-plan', required=True, type=Path, nargs='+')
    parser.add_argument('--output', required=True, type=Path)
    options = parser.parse_args(remaining)
    offset, count, groups, expected, source_name = design[args.dataset]
    corpus, rows = reserve.external(args.external, args.dataset, 100000)
    positions, counts = Counter(), Counter()
    prior_ids, prior_texts, candidates = set(), set(), []
    for row in rows:
        positions[row['group']] += 1
        text = ' '.join(row['query'].casefold().split())
        if positions[row['group']] <= offset:
            prior_ids.add(row['qid'])
            prior_texts.add(text)
        elif row['group'] in groups:
            candidates.append((row, text, positions[row['group']]))
    previous = {r['qid'] for path in options.previous_plan
                for r in json.loads(path.read_text(encoding='utf-8'))['topic_manifest']}
    if not previous <= prior_ids:
        raise ValueError('An earlier reserved query falls outside the excluded prefix')
    chosen, texts, skipped, last = [], set(), [], {}
    for row, text, position in candidates:
        if counts[row['group']] >= count:
            continue
        if text in prior_texts or text in texts:
            skipped.append(row['qid'])
            continue
        chosen.append(row)
        texts.add(text)
        counts[row['group']] += 1
        last[row['group']] = position
    if counts != Counter({g: count for g in groups}) or len(corpus) != expected:
        raise ValueError('Insufficient new unique queries or changed corpus')
    root = options.output/'data/track1_tempo'/args.dataset
    root.mkdir(parents=True, exist_ok=False)
    with (root/'documents.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for doc, content in sorted(corpus.items()):
            stream.write(json.dumps({'id': doc, 'content': content}, ensure_ascii=False)+'\n')
    with (root/'examples_transfer.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for row in chosen:
            stream.write(json.dumps({'id': row['qid'], 'query': row['query']}, ensure_ascii=False)+'\n')
    manifest = [{'qid': r['qid'], 'group': r['group']} for r in chosen]
    plan = {'dataset': args.dataset, 'queries': len(chosen), 'documents': expected,
            'group_sizes': dict(counts), 'skip_per_group': offset, 'take_per_group': count,
            'prior_questions_excluded': len(prior_ids), 'source_sha256': reserve.file_digest(args.external/source_name),
            'topic_sha256': reserve.digest(manifest), 'query_sha256': reserve.digest(chosen),
            'corpus_sha256': reserve.file_digest(root/'documents.jsonl'), 'topic_manifest': manifest,
            'selection': 'hash-order forward scan excluding prior and within-block normalized duplicates',
            'skipped_duplicate_ids': skipped, 'last_examined_position_per_group': last}
    reserve.write(options.output/'transfer-plan.json', plan)
    print(json.dumps({k: v for k, v in plan.items() if k != 'topic_manifest'}), flush=True)


if __name__ == '__main__':
    check = argparse.ArgumentParser(add_help=False)
    check.add_argument('--external', required=True, type=Path)
    check.add_argument('--dataset', required=True, choices=DESIGN)
    check.add_argument('--purpose', choices=('projection', 'query_budget', 'query_guard', 'query_stability', 'query_coverage'), default='projection')
    args, remaining = check.parse_known_args()
    if args.purpose == 'query_stability' and args.dataset == 'musique':
        prepare_unique_stability(args, remaining)
        raise SystemExit(0)
    if args.purpose == 'query_coverage' and args.dataset == 'musique':
        prepare_unique_stability(args, remaining, COVERAGE_DESIGN)
        raise SystemExit(0)
    design = {'projection': DESIGN, 'query_budget': BUDGET_DESIGN, 'query_guard': GUARD_DESIGN,
              'query_stability': STABILITY_DESIGN, 'query_coverage': COVERAGE_DESIGN}[args.purpose]
    offset, count, groups, _, _ = design[args.dataset]
    _, rows = reserve.external(args.external, args.dataset, offset+count)
    counts = Counter()
    previous, chosen = set(), set()
    for row in rows:
        counts[row['group']] += 1
        text = ' '.join(row['query'].casefold().split())
        if counts[row['group']] <= offset:
            previous.add(text)
        elif row['group'] in groups:
            chosen.add(text)
    if len(chosen) != count*len(groups) or previous & chosen:
        raise ValueError('The reserved normalized questions overlap or have an unexpected count')
    reserve.DESIGN.update(design)
    sys.argv = [sys.argv[0], '--external', str(args.external), '--dataset', args.dataset, *remaining]
    reserve.main()
