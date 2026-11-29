"""Prepare a disjoint MuSiQue-Ans block for the frozen RETECO paper pipeline."""

import argparse
from collections import Counter
import json
from pathlib import Path

from eval_balanced_evidence_pairs import external
from replay_independent_evidence_tail import digest, file_digest, write


PREVIOUS_PER_HOP = 112
TOPICS_PER_HOP = 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('external', 'previous-plan', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    corpus, choices = external(args.external, 'musique', PREVIOUS_PER_HOP+TOPICS_PER_HOP)
    counts = Counter()
    excluded = set()
    topics = []
    for row in choices:
        counts[row['group']] += 1
        if counts[row['group']] > PREVIOUS_PER_HOP:
            topics.append(row)
        else:
            excluded.add(row['qid'])
    manifest = [{'qid': row['qid'], 'group': row['group']} for row in topics]
    prior = json.loads(args.previous_plan.read_text(encoding='utf-8'))['musique']['topic_manifest']
    if (len(corpus) != 21100 or counts != Counter({'2-hop':144, '3-hop':144, '4-hop':144}) or
            not {r['qid'] for r in prior} <= excluded or len({r['qid'] for r in manifest}) != 96 or
            {r['qid'] for r in manifest} & excluded):
        raise ValueError('The new 96-topic block must be disjoint from the earlier blocks')
    root = args.output / 'data' / 'track1_tempo' / 'musique'
    root.mkdir(parents=True, exist_ok=False)
    with (root/'documents.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for d, text in sorted(corpus.items()):
            stream.write(json.dumps({'id': d, 'content': text}, ensure_ascii=False)+'\n')
    with (root/'examples_transfer.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for row in topics:
            stream.write(json.dumps({'id': row['qid'], 'query': row['query']}, ensure_ascii=False)+'\n')
    plan = {'dataset': 'musique', 'queries': len(topics), 'documents': len(corpus),
            'group_sizes': dict(Counter(r['group'] for r in manifest)),
            'prior_queries_excluded': len(excluded),
            'source_sha256': file_digest(args.external/'musique-dev.jsonl'),
            'corpus_sha256': file_digest(root/'documents.jsonl'),
            'input_sha256': digest(topics), 'population_sha256': digest(manifest),
            'topic_manifest': manifest}
    write(args.output/'transfer-plan.json', plan)
    print(json.dumps({k: v for k, v in plan.items() if k != 'topic_manifest'}), flush=True)


if __name__ == '__main__':
    main()
