"""Measure which released TRAIN event and time strings occur in frozen judge excerpts."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from math import isclose, log2
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from audit_retained_evidence_pair import descriptor, key
from audit_train_temporal_guidance import norm
from conditional_residual_retrieval import file_sha, load as read_gzip, save
from official.scorer import load_qrels
from score_anchor_inference import load


EVENT = 'passage_temporal_events'
TIME = 'time_mentions'
SECTION_BREAK = '[Additional excerpt]'


def document_annotations(path, manifest, needed):
    if file_sha(path) != manifest['private_packet_sha256']:
        raise ValueError('Use the original prepared, source-grounded TRAIN release')
    output = defaultdict(lambda:{EVENT:set(),TIME:set()})
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            ident = row['domain'],row['qid'],row['docid']
            if ident in needed:
                for span in row['grounded_spans']:
                    if span['kind'] in (EVENT,TIME):
                        value = norm(span['annotation'])
                        if value:
                            output[ident][span['kind']].add(value)
    return output


def visible(text, spans):
    sections = [norm(t) for t in text.split(SECTION_BREAK)]
    hits = [{kind:any(re.search(r'(?<!\w)'+re.escape(value)+r'(?!\w)',section) for value in choices)
             for kind,choices in spans.items()} for section in sections]
    return {'event_strings_available':len(spans[EVENT]),'time_strings_available':len(spans[TIME]),
            'first_event':bool(hits[0][EVENT]),'first_time':bool(hits[0][TIME]),
            'any_event':any(v[EVENT] for v in hits),'any_time':any(v[TIME] for v in hits),
            'same_excerpt':any(v[EVENT] and v[TIME] for v in hits),'excerpts':len(sections)}


def summarize(rows):
    states = tuple(sorted({r['rank8_group'] for r in rows}))
    totals = {}
    for kind in ('incumbent','challenger'):
        observed = [d for r in rows for d in r['documents'] if d['role']==kind and d['positive']]
        totals[kind] = {**{n:sum(bool(d[n]) for d in observed) for n in
                          ('event_strings_available','time_strings_available','first_event','first_time',
                           'any_event','any_time','same_excerpt')},
                        'positive_pairs':len(observed),
                        'positive_with_both_string_types':sum(bool(d['event_strings_available'] and d['time_strings_available']) for d in observed)}
    domains = defaultdict(list)
    for row in rows:
        domains[row['domain']].append(row)
    gain = {state:mean(sum(r['oracle_gain'] for r in group if r['rank8_group']==state)/len(group) for group in domains.values())
            for state in states}
    return {'questions':len(rows),'visibility':totals,'rank8_gain':gain,'rank8_groups':dict(Counter(r['rank8_group'] for r in rows)),
            'rank8_total_gain':sum(gain.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fixture','lock','data-root','grounded-private','grounded-manifest','displacement-results','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Write the audit to a fresh output')
    start = perf_counter()
    lock = load(args.lock)
    original = load(args.fixture)['rows']
    if lock['fixture_sha256'] != file_sha(args.fixture) or lock['rows'] != [descriptor(r) for r in original] or len(original)!=351:
        raise ValueError('Expected the same full 351-query rank-eight packet')
    needed = {(*key(r),d) for r in original for d in (r['current'][7],*r['offers'])}
    annotations = document_annotations(args.grounded_private,read_gzip(args.grounded_manifest),needed)
    paths = {r['domain']: args.data_root/r['domain']/'qrels_train.txt' for r in original}
    labels = {d:load_qrels(path) for d,path in paths.items()}
    displacement = read_gzip(args.displacement_results)['summaries']
    records = []
    empty = {EVENT:set(),TIME:set()}
    for row in original:
        d,q = key(row)
        old = row['current'][7]
        text = {a['challenger']:a['ch_text'] for a in row['actions']}
        text[old], = {a['inc_text'] for a in row['actions']}
        positive = labels[d][q]
        documents = []
        for doc,excerpt in text.items():
            evidence = visible(excerpt,annotations.get((d,q,doc),empty))
            documents.append(dict(docid=doc,role='incumbent' if doc==old else 'challenger',
                                  positive=doc in positive,**evidence))
        if any((r['event_strings_available'] or r['time_strings_available']) and not r['positive'] for r in documents):
            raise ValueError(f'Guidance links to a nonpositive document on {d}/{q}')
        offers = [r for r in documents if r['role']=='challenger' and r['positive']]
        can_gain = old not in positive and bool(offers)
        state = 'no_positive_replacement'
        if can_gain:
            state = 'visible_event' if any(r['any_event'] for r in offers) else (
                'event_only_outside_excerpt' if any(r['event_strings_available'] for r in offers) else 'no_grounded_event_label')
        gain = (1/log2(9))/sum(1/log2(i+2) for i in range(min(len(positive),10))) if can_gain else 0.
        records.append(dict(domain=d,qid=q,panel=row['panel'],documents=documents,oracle_gain=gain,rank8_group=state))
    panels = {name:summarize([r for r in records if r['panel']==name or name=='reteco_351'])
              for name in ('reserve-109','reserve-242','reteco_351')}
    for name,panel in panels.items():
        expected = displacement[name]['candidate_oracle']['8']['replace']['ndcg']-displacement[name]['baseline']
        if not isclose(panel['rank8_total_gain'],expected,abs_tol=1e-12):
            raise ValueError(f'Visibility groups do not reproduce the archived fixed-offer oracle on {name}')
    save(args.output,dict(panels=panels,rows=records,cpu_seconds=perf_counter()-start,model_calls=0,prompt_tokens=0,
                          source_sha256={k:file_sha(p) for k,p in [('fixture_lock',args.lock),('grounded_manifest',args.grounded_manifest),
                                                                   ('displacement_results',args.displacement_results)]},
                          qrels_sha256={d:file_sha(p) for d,p in paths.items()}))
    print(panels,flush=True)


if __name__ == '__main__':
    main()
