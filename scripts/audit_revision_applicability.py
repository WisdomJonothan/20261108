"""Assess where local revision alignment can affect RETECO rank-one decisions."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from coverage_cf_bound import ndcg10, read_qrels, read_steps
from eval_evidence_preview_routing import digest, group_by, read, swap, write
from eval_revision_evidence import make_bindings, tags
from replay_temporal_binding import question


ARMS = ('base','any_swap','close_pair','close_dated_query','close_scoped_query','close_temporal_edit')
UNION_ARMS = ('any_outside','aligned_to_head','aligned_to_tail','aligned_to_either','dated_aligned','scoped_date_edit')


def lead(text):
    # Preserve a contiguous part of the original archived selection.
    return ' '.join(text.split('[Additional excerpt]',1)[0].split()[:166])


def source_rows(files):
    old = [r for file in files for r in read(file)['per_query']]
    if len(old)!=883 or len({(r['domain'],r['qid']) for r in old})!=883:
        raise ValueError('Expected the five fixed training panels')
    return old


def prepare(args):
    old = source_rows(args.inputs)
    started = perf_counter()
    rows = []
    for r in old:
        base = r['current']
        if r['docs'][:len(base)]!=base or len(set(base))!=10 or not len(r['excerpts'])>=4:
            raise ValueError(f'Candidate drift on {r["qid"]}')
        scope = question(r['query'])
        dates = bool(tags(r['query']))
        texts = [lead(x) for x in r['excerpts'][:4]]
        seen = []
        for i,d in enumerate(texts[1:],1):
            view = make_bindings([texts[0],d])
            if view:
                seen.append({'position':i,'span':view,'dates_differ':tags(texts[0]).keys()!=tags(d).keys(),
                             'text_digests':[digest(texts[0]),digest(d)]})
        rows.append({'group':r['domain'],'qid':r['qid'],'panel':r['panel'],'base':base,'aligned':seen,
                     'dated_query':dates,'scope':scope[0] if scope else None})
    print('Frozen native',len(rows),digest(rows),flush=True)
    return {'input_sha256':digest(rows),'prepare_seconds':perf_counter()-started,'rows':rows}


def compatible_indices(row):
    matches = [x['position'] for x in row['aligned']]
    return {'base':[],'any_swap':[1,2,3],'close_pair':matches,
            'close_dated_query':matches if row['dated_query'] else [],
            'close_scoped_query':matches if row['scope'] else [],
            'close_temporal_edit':[x['position'] for x in row['aligned'] if x['dates_differ']] if row['scope'] else []}


def evaluate(args):
    registered = read(args.prepared)
    rows = registered['rows']
    if registered['input_sha256']!=digest(rows):
        raise ValueError('Frozen candidate inventory changed')
    started = perf_counter()
    stats, scores = Counter(), {}
    groups = group_by(rows)
    for domain, batch in groups.items():
        gold = read_qrels(args.data/domain/'qrels_train.txt')
        for r in batch:
            refs = gold[r['qid']]
            base = ndcg10(r['base'],refs)
            permitted = compatible_indices(r)
            r['grades'] = {a:max([base]+[ndcg10(swap(r['base'],0,j),refs) for j in options])
                           for a,options in permitted.items()}
            stats['scoped_queries'] += r['scope'] is not None
            stats['dated_queries'] += r['dated_query']
            for arm, options in permitted.items():
                stats[arm+'_eligible_queries'] += bool(options)
                stats[arm+'_eligible_pairs'] += len(options)
                stats[arm+'_could_help'] += r['grades'][arm] > base + 1.e-12
        scores[domain] = {a:mean(r['grades'][a] for r in batch) for a in ARMS}
    macro = {a:mean(g[a] for g in scores.values()) for a in ARMS}
    print('Native comparison',dict(stats),macro,flush=True)
    return registered | {'counts':dict(stats),'domain_ndcg10':scores,'macro_ndcg10':macro,
                         'evaluate_seconds':perf_counter()-started,'native_threshold_met':stats['close_temporal_edit_eligible_queries']>=25}


def union_prepare(args):
    started = perf_counter()
    rows = []
    for r in source_rows(args.inputs):
        base, docs = r['current'], r['docs']
        if len(docs)!=len(r['excerpts']) or len(set(docs))!=len(docs) or docs[:10]!=base:
            raise ValueError('Mismatch in the archived candidate union')
        texts = [lead(t) for t in r['excerpts']]
        bags = [Counter(t.casefold().split()) for t in texts]
        sizes = [sum(b.values()) for b in bags]
        focus = bool(tags(r['query']))
        scope = question(r['query']) is not None
        admitted = {}
        for i in (0,9):
            near = []
            for j,d in enumerate(docs[10:],10):
                if sizes[i]+sizes[j]==0 or 2*sum((bags[i]&bags[j]).values()) < .82*(sizes[i]+sizes[j]):
                    continue
                aligned = make_bindings([texts[i],texts[j]])
                if aligned:
                    near.append({'doc':d,'dates_differ':tags(texts[i]).keys()!=tags(texts[j]).keys(),'ratio':aligned['ratio']})
            admitted[str(i+1)] = near
        rows.append({'group':r['domain'],'qid':r['qid'],'panel':r['panel'],'base':base,'outside':docs[10:],
                     'has_date':focus,'scoped_query':scope,'aligned':admitted})
    print('Frozen archived candidate union',len(rows),digest(rows),flush=True)
    return {'input_sha256':digest(rows),'prepare_seconds':perf_counter()-started,'rows':rows}


def sources_by_rule(row):
    head, tail = row['aligned']['1'], row['aligned']['10']
    both = {e['doc'] for e in head+tail}
    date = {e['doc'] for e in head+tail if e['dates_differ']}
    return {'any_outside':row['outside'],'aligned_to_head':[e['doc'] for e in head],'aligned_to_tail':[e['doc'] for e in tail],
            'aligned_to_either':both,'dated_aligned':both if row['has_date'] else [],
            'scoped_date_edit':date if row['scoped_query'] else []}


def union_evaluate(args):
    packet = read(args.prepared)
    if digest(packet['rows'])!=packet['input_sha256']:
        raise ValueError('Frozen outside-candidate population changed')
    started = perf_counter()
    score, counts = {}, {a:Counter() for a in UNION_ARMS}
    rows = packet['rows']
    for domain, batch in group_by(rows).items():
        folder = args.data/domain
        gold = read_qrels(folder/'qrels_train.txt')
        steps = read_steps(folder/'qrels_steps_train.txt')
        for r in batch:
            prior = r['base']
            relevant = gold[r['qid']]
            labeled_steps = steps.get(r['qid'],{})
            old_covered = {s for s,docs in labeled_steps.items() if set(prior)&docs}
            original = ndcg10(prior,relevant)
            choices = sources_by_rule(r)
            outcomes = {}
            for name, docs in choices.items():
                counts[name]['queries'] += bool(docs)
                counts[name]['candidates'] += len(docs)
                # At fixed rank ten every judged-positive entrant has the same gain.
                entrants = [x for x in r['outside'] if x in docs and x in relevant] if prior[-1] not in relevant else []
                winner = entrants[0] if entrants else None
                score_now = ndcg10(prior[:9]+[winner],relevant) if winner else original
                counts[name]['improvable'] += bool(winner)
                new = None
                if labeled_steps and winner:
                    new = len({s for s,options in labeled_steps.items() if winner in options}-old_covered)
                    counts[name]['improvable_with_step_labels'] += 1
                    counts[name]['winner_adds_step'] += new>0
                    counts[name]['any_winner_adds_step'] += any(e in options for e in entrants for s,options in labeled_steps.items() if s not in old_covered)
                outcomes[name] = {'entrant':winner,'ndcg10':score_now,'steps_added':new}
            r['score'] = original
            r['admission'] = outcomes
        score[domain] = {'base':mean(r['score'] for r in batch)} | {
            arm:mean(r['admission'][arm]['ndcg10'] for r in batch) for arm in UNION_ARMS}
    macro = {a:mean(v[a] for v in score.values()) for a in ('base',*UNION_ARMS)}
    print('Candidate-union admission',{a:dict(v) for a,v in counts.items()},macro,flush=True)
    return packet | {'counts':{a:dict(v) for a,v in counts.items()},'domain_macro':macro,'by_domain':score,
                     'evaluate_seconds':perf_counter()-started}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage',required=True)
    stages = {'prepare':prepare,'evaluate':evaluate,'union-prepare':union_prepare,'union-evaluate':union_evaluate}
    for k in stages:
        parser = sub.add_parser(k)
        if k.endswith('prepare'):
            parser.add_argument('--inputs',nargs=3,type=Path,required=True)
        else:
            parser.add_argument('--prepared',type=Path,required=True)
            parser.add_argument('--data',type=Path,required=True)
        parser.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    write(args.output, stages[args.stage](args))


if __name__=='__main__':
    main()
