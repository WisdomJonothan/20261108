"""Recompute score drift, candidate order and hardware counters from a pointwise replay."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from audit_pinned_pointwise_models import read, sha


def same_rank(old, new, depth):
    return old[:depth] == new[:depth]


def check(packet, replay, locked):
    if not (packet['variant'] == replay['variant'] == locked['variant']):
        raise ValueError('Source and replay model roles differ')
    views = list(locked['views'])
    measurements = {v: defaultdict(list) for v in views}
    for expected, observed, exported in zip(packet['rows'], replay['rows'], replay['agreement'], strict=True):
        key = (expected['domain'], expected['qid'])
        if any(key != (r['domain'], r['qid']) for r in (observed, exported)) or expected['docs'] != observed['docs']:
            raise ValueError(f'Topic or document order differs on {key}')
        for view in views:
            archived = expected['archived_scores'][view]
            live = observed['scores'][view]
            errors = [abs(a-b) for a, b in zip(archived, live, strict=True)]
            before = sorted(range(len(archived)), key=lambda i: -archived[i])
            after = sorted(range(len(live)), key=lambda i: -live[i])
            known = exported['views'][view]
            if (known['changed_logits'] != sum(e > 0 for e in errors) or known['max_logit_delta'] != max(errors)
                    or known['exact_top10'] != same_rank(before, after, 10)):
                raise ValueError(f'Exported agreement summary differs on {key}/{view}')
            measurements[view]['errors'].extend(errors)
            measurements[view]['topics'].append(dict(domain=key[0], qid=key[1], changed_logits=sum(e>0 for e in errors),
                exact_top1=same_rank(before, after, 1), exact_top10=same_rank(before, after, 10),
                same_top10_members=set(before[:10]) == set(after[:10]), exact_full_order=before == after))
    return measurements


def tokens_by_view(rows, view, batch_size):
    groups = defaultdict(list)
    for row in rows:
        groups[row['domain']].extend(map(len, row['inputs'][view]))
    batches = [lengths[i:i+batch_size] for lengths in groups.values() for i in range(0, len(lengths), batch_size)]
    return dict(prompts=sum(map(len, batches)), tokens=sum(sum(b) for b in batches),
                padded_tokens=sum(max(b)*len(b) for b in batches), batches=len(batches))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source','input-lock','replay','output'):
        p.add_argument(f'--{name}', type=Path, required=True)
    a = p.parse_args()
    packet, locked, replay = read(a.source), read(a.input_lock), read(a.replay)
    if (replay['packet_sha256'] != sha(a.source) or replay['input_lock_sha256'] != sha(a.input_lock)
            or locked['packet_sha256'] != sha(a.source)):
        raise ValueError('Replay source or input lock changed')
    evaluated = check(packet, replay, locked)
    n = len(replay['rows'])
    views = {}
    for v, rows in evaluated.items():
        cost = replay['view_costs'][v]
        counts = tokens_by_view(packet['rows'], v, replay['batch'])
        if any(cost[k] != count for k,count in counts.items()):
            raise ValueError(f'Hardware prompt counters differ for {v}')
        for k in ('prompts', 'tokens'):
            if counts[k] != locked['views'][v][k]:
                raise ValueError(f'Prompt lock differs for {v}/{k}')
        errors = rows['errors']
        agreement = {key: sum(row[key] for row in rows['topics']) for key in
                     ('exact_top1', 'exact_top10', 'same_top10_members', 'exact_full_order')}
        views[v] = dict(logits=len(errors), changed_logits=sum(e>0 for e in errors), mae=mean(errors),
                        max_abs_delta=max(errors), agreement=agreement, per_topic=rows['topics'], cost=cost)
    seconds = sum(v['cost']['seconds'] for v in views.values())
    aggregate = dict(seconds_per_query=seconds/n, throughput_queries_per_gpu_second=n/seconds,
                     gpu_hours_per_thousand=seconds/n/3.6,
                     max_allocated_mib=max(v['cost']['peak_allocated_mib'] for v in views.values()),
                     max_reserved_mib=max(v['cost']['peak_reserved_mib'] for v in views.values()), paid_api_calls=0)
    output = dict(variant=replay['variant'], model_revision=replay['model_revision'], gpu=replay['gpu'],
                  model_load_seconds=replay['load_seconds'], topics=n, views=views, aggregate=aggregate,
                  replay_sha256=sha(a.replay), input_lock_sha256=sha(a.input_lock))
    with a.output.open('x', encoding='utf-8') as file:
        json.dump(output,file,indent=2)
        file.write('\n')
    print(f"{output['variant']} verified {n} topics and {sum(v['logits'] for v in views.values())} scores")


if __name__=='__main__':
    main()
