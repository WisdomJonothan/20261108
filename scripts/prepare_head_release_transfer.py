"""Reserve new external questions and reproduce the established shared corpora."""

import argparse
from collections import Counter
import json
from pathlib import Path

from eval_balanced_evidence_pairs import external
from replay_independent_evidence_tail import digest, file_digest, write


DESIGN = {
    'musique': (144, 48, ('2-hop', '3-hop', '4-hop'), 21100, 'musique-dev.jsonl'),
    'multihop_news': (112, 24, ('temporal_query',), 609, 'news-queries.json'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DESIGN)
    parser.add_argument('--previous-plan', required=True, type=Path, nargs='+')
    for name in ('external', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    offset, count, subtypes, documents, query_source = DESIGN[args.dataset]
    corpus, sample = external(args.external, args.dataset, offset+count)
    position = Counter()
    known, chosen = set(), []
    for row in sample:
        group = row['group']
        position[group] += 1
        if position[group] <= offset:
            known.add(row['qid'])
        elif group in subtypes:
            chosen.append(row)
    previous = set()
    for path in args.previous_plan:
        plan = json.loads(path.read_text(encoding='utf-8'))
        if 'topic_manifest' not in plan:
            plan = plan[args.dataset]
        previous.update(r['qid'] for r in plan['topic_manifest'])
    manifest = [{'qid': r['qid'], 'group': r['group']} for r in chosen]
    current = {r['qid'] for r in manifest}
    counts = Counter(r['group'] for r in manifest)
    if (len(corpus) != documents or counts != Counter({g: count for g in subtypes})
            or len(current) != len(manifest) or current & (known | previous) or not previous <= known):
        raise ValueError('External sample or corpus does not match the reserved design')
    root = args.output/'data'/'track1_tempo'/args.dataset
    root.mkdir(parents=True, exist_ok=False)
    with (root/'documents.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for doc, text in sorted(corpus.items()):
            stream.write(json.dumps({'id': doc, 'content': text}, ensure_ascii=False)+'\n')
    with (root/'examples_transfer.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for r in chosen:
            stream.write(json.dumps({'id': r['qid'], 'query': r['query']}, ensure_ascii=False)+'\n')
    plan = {'dataset': args.dataset, 'queries': len(chosen), 'documents': documents,
            'group_sizes': dict(counts), 'skip_per_group': offset, 'take_per_group': count,
            'prior_questions_excluded': len(known), 'source_sha256': file_digest(args.external/query_source),
            'topic_sha256': digest(manifest), 'query_sha256': digest(chosen),
            'corpus_sha256': file_digest(root/'documents.jsonl'), 'topic_manifest': manifest}
    write(args.output/'transfer-plan.json', plan)
    print(json.dumps({k:v for k,v in plan.items() if k != 'topic_manifest'}), flush=True)


if __name__ == '__main__':
    main()
