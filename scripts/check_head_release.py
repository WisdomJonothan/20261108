"""Independently regrade fixed predictions and measure first-swap nomination headroom."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def fingerprint(value, *, compact=False):
    options = {'separators': (',', ':')} if compact else {}
    return hashlib.sha256(json.dumps(value, sort_keys=True, **options).encode()).hexdigest()


def label_bank(rows, data, external, dataset):
    refs = defaultdict(set)
    wanted = {r['qid']:r['domain'] for r in rows}
    if data:
        for d in {r['domain'] for r in rows}:
            with (data/d/'qrels_train.txt').open(encoding='utf-8') as stream:
                for line in stream:
                    q, _, doc, rel = line.split()
                    if int(rel)>0:
                        refs[d,q].add(doc)
    elif dataset=='musique':
        with (external/'musique-dev.jsonl').open(encoding='utf-8') as stream:
            for l in stream:
                r = json.loads(l)
                if r['id'] in wanted:
                    refs[wanted[r['id']],r['id']].update(
                        'wiki-'+fingerprint([s['title'],s['paragraph_text']])[:24]
                        for s in r['paragraphs'] if s['is_supporting'])
    elif dataset=='multihop_news':
        queries = json.loads((external/'news-queries.json').read_text(encoding='utf-8'))
        for q,d in wanted.items():
            refs[d,q].update('news-'+fingerprint(s['url'])[:24]
                             for s in queries[int(q)]['evidence_list'])
    else:
        raise ValueError(f'Unexpected independent dataset {dataset}')
    return refs


def ndcg(ids, relevant):
    total = sum(1/math.log2(i+2) for i in range(min(10,len(relevant))))
    if total == 0:
        return 0.
    return sum(1/math.log2(i+2) for i,d in enumerate(ids) if d in relevant)/total


def swap(ids, slot):
    copy = ids.copy()
    copy[0],copy[slot] = copy[slot],copy[0]
    return copy


def check(rows, gold, expected):
    collected = defaultdict(lambda:defaultdict(list))
    opportunity = Counter()
    for r in rows:
        d, q = r['domain'], r['qid']
        labels = gold[d,q]
        ids = r['current']
        proposal = [ids[i] for i in r['proposed_order']]
        if len(ids)!=10 or len(set(ids))!=10 or set(ids)!=set(proposal) or len(proposal)!=10:
            raise ValueError('An arm changed the ten result IDs')
        protected = [ids[0]]+[v for v in proposal if v!=ids[0]]
        variants = {'current':ids,'protected':protected,'unrestricted':proposal,
                    'oracle':protected if ids[0] in labels else proposal}
        variants.update({k:proposal if v>1e-12 else protected for k,v in r['margins'].items()})
        for a,ranking in variants.items():
            collected[a][d].append(ndcg(ranking,labels))
        nomination = r['proposed_order'][0]
        base = ndcg(ids,labels)
        chosen = max(base,ndcg(swap(ids,nomination),labels))
        best = max(ndcg(swap(ids,i),labels) for i in range(10))
        collected['oracle_same_nomination'][d].append(chosen)
        collected['oracle_any_first_swap'][d].append(best)
        opportunity.update(queries=1, improvement_possible=best>base+1e-12,
                           helpful_nomination=chosen>base+1e-12,
                           additional_headroom=best>chosen+1e-12)
    scores = {a:mean(mean(x) for x in v.values()) for a,v in collected.items()}
    for a,v in expected['scores'].items():
        if abs(scores[a]-v)>1e-12:
            raise ValueError(f'Independent replay disagrees for {a}')
    return {'queries':len(rows),'opportunities':opportunity,'original':scores['current'],
            'oracle_same_nomination':scores['oracle_same_nomination'],
            'oracle_any_first_swap':scores['oracle_any_first_swap']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('ranks','summary','output'):
        p.add_argument('--'+name, required=True, type=Path)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument('--data',type=Path)
    data.add_argument('--external',type=Path)
    args = p.parse_args()
    with gzip.open(args.ranks,'rt',encoding='utf-8') as stream:
        frozen = json.load(stream)
    if fingerprint(frozen['rows'],compact=True)!=frozen['rank_sha256']:
        raise ValueError('Frozen rank bytes differ')
    report = json.loads(args.summary.read_text(encoding='utf-8'))
    if report['rank_sha256']!=frozen['rank_sha256']:
        raise ValueError('Summary differs from the rank file')
    dataset = frozen.get('dataset') or frozen.get('population',{}).get('dataset')
    rows = [r for group in frozen['rows'].values() for r in group]
    labels = label_bank(rows,args.data,args.external,dataset)
    scores = report['panels'] if args.data else report['results']
    checked = {k:check(v,labels,scores[k]) for k,v in frozen['rows'].items()}
    result = {'rank_sha256':frozen['rank_sha256'],'independently_regraded':True,'groups':checked}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
