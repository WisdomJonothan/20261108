"""Trace wide-reader misses to literal evidence visibility in the exact excerpts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from audit_anchor_prompt_outliers import trim_words
from audit_judged_excerpt_visibility import EVENT, TIME, document_annotations, visible
from audit_pinned_pointwise_models import read
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import passages, terms
from conditional_residual_retrieval import file_sha, load, save
from replay_incumbent_evidence import key
from score_specialist_shortlists import evidence


def event_state(shown, possible):
    if shown['any_event']:
        return 'displayed'
    if not shown['event_strings_available']:
        return 'no_grounded_event_annotation'
    return 'alternative_window' if possible['any_event'] else 'no_matching_window'


def audit(args):
    start = perf_counter()
    lock = load(args.reader_lock)
    frozen = load(args.predictions)
    graded = load(args.results)
    manifest = args.work/'width-60.json'
    if (lock['panel']!='reserve-109' or file_sha(manifest)!=lock['manifests']['60']
            or graded['prediction_sha256']!=file_sha(args.predictions)):
        raise ValueError('Use the original wide manifest and the frozen scored control')
    original = {key(r):r for r in read(manifest)['queries']}
    scored = {key(r):r for r in graded['rows']}
    if not len(original)==len(scored)==109 or not (original.keys()==scored.keys()=={key(r) for r in frozen['rows']}):
        raise ValueError('Expected 109 identical query identities')
    if any(r['docs']!=original[key(r)]['docs'] for r in frozen['rows']):
        raise ValueError('The scored document order differs from the reader manifest')
    need = defaultdict(set)
    for (domain,_),row in scored.items():
        need[domain].update(p['doc'] for p in row['positives'])
    paths = {d:args.work/'corpus'/d/'documents.jsonl' for d in need}
    hashes = {d:file_sha(path) for d,path in paths.items()}
    if hashes != {d:lock['sources'][d]['corpus_subset_sha256'] for d in paths}:
        raise ValueError('The staged corpus differs from the version scored by the reader')
    texts = {d:read_documents(path,need[d]) for d,path in paths.items() if need[d]}
    ids = {(d,q,p['doc']) for (d,q),row in scored.items() for p in row['positives']}
    spans = document_annotations(args.grounded_private,load(args.grounded_manifest),ids)
    empty = {EVENT:set(),TIME:set()}
    groups = {'all':Counter(), 'missed_both':Counter(), 'on_at_least_one':Counter()}
    rows = []
    for d,q in original:
        row = original[d,q]
        for pos in scored[d,q]['positives']:
            doc = pos['doc']
            if doc not in row['docs'][14:]:
                raise ValueError('The positive must come from the wider read region')
            vocab = terms(row['query'])
            text = texts[d][doc]
            annotation = spans.get((d,q,doc),empty)
            shown = visible(evidence(text,vocab,'dispersed'),annotation)
            windows = [visible(trim_words(w,2048,256),annotation) for w in passages(text,vocab)]
            possible = {k:any(w[k] for w in windows) for k in ('any_event','any_time','same_excerpt')}
            stage = 'on_at_least_one' if pos['raw']['direct'] or pos['ballots']['direct'] else 'missed_both'
            state = event_state(shown,possible)
            for name in ('all',stage):
                groups[name].update({'count':1,state:1,'has_time_annotation':int(bool(shown['time_strings_available'])),
                                     'visible_time':int(shown['any_time']),'visible_event_and_time':int(shown['same_excerpt']),
                                     'possible_event_and_time':int(possible['same_excerpt'])})
            rows.append(dict(domain=d,qid=q,docid=doc,stage=stage,event_state=state,displayed=shown,reachable=possible,
                             direct_status=pos['direct_status'],in_final=pos['final']['direct']))
    if len(rows)!=82 or groups['missed_both']['count']!=62:
        raise ValueError('The published 82-positive exposure funnel changed')
    save(args.output,dict(groups={k:dict(v) for k,v in groups.items()}, rows=rows,
         sources={p.name:file_sha(p) for p in (args.reader_lock,manifest,args.predictions,args.results,args.grounded_manifest)},
         corpus_sha256=hashes, cpu_seconds=perf_counter()-start, model_calls=0, input_tokens=0, gpu_seconds=0, paid_api_calls=0))
    print(dict(groups),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work','reader-lock','predictions','results','grounded-private','grounded-manifest','output'):
        cli.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    audit(args)


if __name__ == '__main__':
    main()
