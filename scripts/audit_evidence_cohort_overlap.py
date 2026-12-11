"""Check identity, family and judged-support overlap in locked TRAIN panels."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import components
from official.scorer import load_qrels


def cohorts(archive):
    paths = [archive/f'evidence_reading_width_{n}_lock_20261211.json.gz' for n in (109, 242)]
    paths.append(archive/'crossed_three_pass_ballots_predictions_20261211.json.gz')
    groups = {}
    for path in paths[:2]:
        bundle = load(path)
        groups[bundle['panel']] = bundle['rows']
    groups.update(load(paths[2])['panels'])
    if {p: len(r) for p,r in groups.items()} != {'reserve-109': 109, 'reserve-242': 242,
            'holdout-186': 186, 'confirmation-155': 155}:
        raise ValueError('Unexpected cohort sizes')
    return groups, {path.name: file_sha(path) for path in paths}


def read_topics(path, selected):
    topics = {}
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip():
                topic = json.loads(line)
                if topic['id'] in selected:
                    text = ' '.join(topic['query'].casefold().split())
                    topics[topic['id']] = sha256(text.encode()).hexdigest()
    if topics.keys() != selected:
        raise ValueError(f'Missing locked TRAIN questions in {path.name}')
    return topics


def pair_summary(first, second):
    texts = {r['text_sha256'] for r in first} & {r['text_sha256'] for r in second}
    family_a = {(r['domain'],r['family']) for r in first}
    family_b = {(r['domain'],r['family']) for r in second}
    docs_a = {(r['domain'],t) for r in first for t in r['positive_ids']}
    docs_b = {(r['domain'],t) for r in second for t in r['positive_ids']}
    connected = {r['component'] for r in first} & {r['component'] for r in second}
    return dict(overlapping_domains=sorted({r['domain'] for r in first} & {r['domain'] for r in second}),
                exact_text_matches=len(texts), shared_families=len(family_a & family_b),
                shared_positive_documents=len(docs_a & docs_b), shared_components=len(connected),
                first_queries_in_shared_components=sum(r['component'] in connected for r in first),
                second_queries_in_shared_components=sum(r['component'] in connected for r in second))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','data-root','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    panels, sources = cohorts(args.archive)
    ids = defaultdict(set)
    for group in panels.values():
        for r in group:
            if r['qid'] in ids[r['domain']]:
                raise ValueError(f'Duplicate cohort topic {r["domain"]}/{r["qid"]}')
            ids[r['domain']].add(r['qid'])
    domains = {d: (args.data_root/d/'examples_train.jsonl',args.data_root/d/'qrels_train.txt') for d in ids}
    texts = {d: read_topics(paths[0], ids[d]) for d,paths in domains.items()}
    labels = {d: load_qrels(paths[1]) for d,paths in domains.items()}
    rows = []
    for name, group in panels.items():
        for original in group:
            d,q = original['domain'],original['qid']
            rows.append(dict(domain=d, qid=q, panel=name, text_sha256=texts[d][q], family=q.rsplit('_',1)[0],
                             positive_ids=sorted(labels[d][q])))
    support = [dict(corpus_sha256=r['domain'],positive_ids=[f'family:{r["family"]}', *('doc:'+x for x in r['positive_ids'])])
               for r in rows]
    for r, cluster in zip(rows, components(support), strict=True):
        r['component'] = int(cluster)
    by_panel = {name:[r for r in rows if r['panel']==name] for name in panels}
    totals = {p: dict(queries=len(rows), domains=dict(sorted(Counter(r['domain'] for r in rows).items())))
              for p,rows in by_panel.items()}
    pairs = {f'{a}_with_{b}':pair_summary(by_panel[a],by_panel[b]) for a,b in combinations(panels,2)}
    save(args.output, dict(rows=rows, panels=totals, pairs=pairs, sources=sources,
                           data_sha256={f'{domain}/{path.name}':file_sha(path) for domain,paths in domains.items() for path in paths},
                           model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))


if __name__ == '__main__':
    main()
