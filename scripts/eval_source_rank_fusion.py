"""Measure how source ranks affect new candidates in an otherwise fixed RRF."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from eval_query_guidance_reranking import MODEL_SHA, RECIPE
from ir_metrics import ndcg_at_k
from lib_reteco import load_examples
from official.scorer import load_qrels
from score_query_fusion_ce import digest


METHODS = ('slot_rrf', 'ce', 'half_slot_rrf', 'all_source_rrf', 'new_source_rrf', 'ce_supported_source_rrf')
PRIMARY = 'ce_supported_source_rrf'
PANELS = ('discovery', 'fold0', 'fold1', 'fold2')
RRF_K = 60


def key(row):
    return row['domain'], row['qid']


def family(row):
    return row['domain'], row['qid'].rsplit('_', 1)[0]


def prepare(args):
    original, factor, earlier = (load(p) for p in (args.retrieval, args.factorial, args.discovery))
    assignment = json.loads(args.assignment.read_text(encoding='utf-8'))
    if factor['original_sha256'] != file_sha(args.retrieval) or assignment['sha256'] != digest(assignment['rows']):
        raise ValueError('The retrieval or training-fold lineage changed')
    earlier_keys = {key(r) for r in earlier['rows']}
    earlier_families = {family(r) for r in earlier['rows']}
    components = {key(r): r for r in assignment['rows']}
    prior_components = {components[k]['component'] for k in earlier_keys}
    remainder = [r for r in assignment['rows']
                 if r['component'] not in prior_components and family(r) not in earlier_families]
    if len(earlier_keys) != 183 or len(remainder) != 1022 or len({r['domain'] for r in remainder}) != 13:
        raise ValueError('Unexpected discovery or component-disjoint roster')
    order = lambda r: (assignment['domains'].index(r['domain']), r['qid'])
    panels = {'discovery': [components[key(r)] for r in earlier['rows']]}
    panels.update({f'fold{i}': sorted([r for r in remainder if r['fold'] == i], key=order) for i in range(3)})
    ranked = {key(r): r for r in factor['rows']}
    questions = {}
    for domain in assignment['domains']:
        folder = args.data_root / domain
        for name in ('examples_train.jsonl', 'documents.jsonl'):
            if file_sha(folder / name) != original['sources'][domain][name]:
                raise ValueError(f'Official inputs changed for {domain}')
        ids, texts = load_examples(folder, 'train')
        questions[domain] = dict(zip(ids, texts, strict=True))

    inputs, locked = {}, {}
    for panel, roster in panels.items():
        rows, positions = [], []
        for member in roster:
            d, q = key(member)
            src = ranked[d, q]
            base, pool = (src['pools'][a] for a in ('original', 'both_prefix'))
            prior = src['source_ranks']['both_prefix']
            if any(len(set(x)) != 100 for x in (base, pool)) or base[:80] != pool[:80]:
                raise ValueError('Unequal retrieval budget')
            novel = set(pool) - set(base)
            if not novel <= prior.keys():
                raise ValueError('A new candidate lacks its true source rank')
            source_ranks = {doc: prior[doc] for doc in pool if doc in prior}
            docs = list(dict.fromkeys([*base, *pool]))
            rows.append(dict(dataset=d, domain=d, qid=q, query=questions[d][q], docs=docs))
            positions.append(member | dict(original=base, candidates=pool, source_ranks=source_ranks))
        input_sha = digest(rows)
        query_sha = digest([[r['domain'], r['qid'], digest(r['query'])] for r in rows])
        fit = None
        if panel != 'discovery':
            fit = load(args.archive / f'native_crossfit_{panel}_rankings_20261203.json.gz')['snapshot']
            fit = {k: fit[k] for k in ('base_sha256', 'snapshot_sha256', 'full_state_sha256', 'dtype')}
        inputs[panel] = dict(rows=rows,input_sha256=input_sha,query_sha256=query_sha)
        locked[panel] = dict(rows=positions,input_sha256=input_sha,query_sha256=query_sha,
                             rows_sha256=digest(positions),snapshot=fit)
    args.work.mkdir(parents=True, exist_ok=True)
    destinations = {panel: args.work / f'{panel}-inputs.private.json.gz' for panel in inputs}
    if any(p.exists() for p in destinations.values()):
        raise ValueError('Use a fresh work directory')
    for panel, packet in inputs.items():
        save(destinations[panel], packet)
    save(args.lock, dict(panels=locked,recipe=RECIPE,base_sha256=MODEL_SHA,
                         sources={k:file_sha(getattr(args,k)) for k in ('retrieval','factorial','discovery','assignment')}))
    for panel, packet in inputs.items():
        print(panel,len(packet['rows']),sum(len(r['docs']) for r in packet['rows']),flush=True)


def order_pool(docs, scores, alternative, original, *, limit=10):
    ce = sorted(docs,key=lambda doc:(-scores[doc],doc))
    slots = {doc: i for i,doc in enumerate(docs,1)}
    ce_rank = {doc: i for i,doc in enumerate(ce,1)}
    old_rank = {doc: i for i,doc in enumerate(original,1)}

    def vote(doc, method):
        slot = slots[doc]
        alt = alternative.get(doc,slot)
        novel = doc not in old_rank
        if method == 'all_source_rrf':
            raw = min(old_rank.get(doc,201), alternative.get(doc,201))
            return 0. if raw == 201 else 1/(RRF_K+raw)
        if novel and (method == 'new_source_rrf' or (method == PRIMARY and ce_rank[doc] <= 10)):
            slot = min(slot,alt)
        weight = .5 if method == 'half_slot_rrf' else 1.
        return weight/(RRF_K+slot)

    ranks = {'ce':ce[:limit]}
    for method in METHODS:
        if method != 'ce':
            ranks[method] = sorted(docs, key=lambda d:(-(vote(d,method)+1/(RRF_K+ce_rank[d])),d))[:limit]
    return ranks


def predict(args):
    lock = load(args.lock)
    runs = {}
    for panel in args.panels:
        prepared = lock['panels'][panel]
        path = args.work / f'{panel}-measured.private.json.gz'
        scores = load(path)
        fit = prepared['snapshot']
        expected_model = fit['full_state_sha256'] if fit else lock['base_sha256']
        if (digest(prepared['rows']) != prepared['rows_sha256'] or digest(scores['rows']) != scores['row_sha256']
                or scores['recipe'] != lock['recipe'] or scores['model_sha256'] != expected_model
                or scores.get('crossfit_snapshot') != fit
                or any(prepared[k] != scores[k] for k in ('input_sha256','query_sha256'))):
            raise ValueError(f'Measured {panel} rows do not match the frozen inputs')
        rows = []
        for seed, measured in zip(prepared['rows'], scores['rows'], strict=True):
            original, pool = seed['original'], seed['candidates']
            docs = list(dict.fromkeys([*original,*pool]))
            if key(seed) != key(measured) or docs != measured['docs']:
                raise ValueError(f'Wrong query-document join in {panel}')
            bank = dict(zip(docs,measured['documents'],strict=True))
            if any(v['model_inputs'] != 1 or not isfinite(v['score']) for v in bank.values()):
                raise ValueError('Each candidate must have one finite score')
            logits = {d: v['score'] for d,v in bank.items()}
            ranks = order_pool(pool,logits,seed['source_ranks'],original)
            ranks['original_rrf'] = order_pool(original,logits,{},original)['slot_rrf']
            rows.append(seed | dict(ranks=ranks, input_tokens={
                'original':sum(bank[d]['input_tokens'] for d in original),
                'candidates':sum(bank[d]['input_tokens'] for d in pool)}))
        runs[panel] = dict(rows=rows,rows_sha256=digest(rows),cost=scores['new_cost'],
                           measurement_sha256=file_sha(path),model_sha256=expected_model)
    save(args.output, dict(runs=runs,lock_sha256=file_sha(args.lock),extra_fusion_model_calls=0))


def evaluate(args):
    packet = load(args.predictions)
    primary_controls = ('ce', 'half_slot_rrf', 'all_source_rrf', 'new_source_rrf')
    pairs = [(m,'slot_rrf') for m in (*METHODS,'original_rrf') if m!='slot_rrf']
    pairs.extend((PRIMARY, m) for m in primary_controls)
    names = [f'{a}_vs_{b}' for a,b in pairs]
    raw, result, groups = [], [], defaultdict(list)
    for run in packet['runs'].values():
        if digest(run['rows']) != run['rows_sha256']:
            raise ValueError('Frozen rankings changed')
        raw.extend(run['rows'])
    if len({key(r) for r in raw}) != len(raw):
        raise ValueError('Repeated evaluation question')
    paths = {r['domain']:args.data_root/r['domain']/'qrels_train.txt' for r in raw}
    labels = {d:load_qrels(p) for d,p in paths.items()}
    for row in raw:
        d,q = key(row)
        positive = labels[d][q]
        ranks = row['ranks']
        additions = (set(row['candidates']) - set(row['original'])) & positive
        metrics = {arm:ndcg_at_k(rank,positive) for arm,rank in ranks.items()}
        trace = {arm:movements(ranks['slot_rrf'],ranks[arm],positive) | {
            'new_source_positives_top10':len(additions & set(ranks[arm]))} for arm in ranks}
        groups[d].append(len(result))
        result.append(dict(domain=d,qid=q,component=row['component'],ndcg=metrics,movements=trace,
                           novel_positives=len(additions), input_tokens=row['input_tokens']))
    matrix = np.asarray([[r['ndcg'][a]-r['ndcg'][b] for a,b in pairs] for r in result])
    intervals = paired_intervals(raw,[np.asarray(v) for v in groups.values()],matrix,list(groups),names,
                                 cluster_labels=[r['component'] for r in result])
    macro = lambda get: mean(mean(get(result[i]) for i in ids) for ids in groups.values())
    summary = {a:dict(ndcg=macro(lambda r:r['ndcg'][a]),
                      counts={m:sum(r['movements'][a][m] for r in result)
                              for m in ('entrants','departures','new_source_positives_top10')},
                      nDCG_movements={m:macro(lambda r:r['movements'][a][m])
                                      for m in ('admission_ndcg','departure_ndcg','retained_ndcg')})
               for a in result[0]['ndcg']}
    main = intervals['estimates'][f'{PRIMARY}_vs_slot_rrf']
    confirmation = set(packet['runs']) == set(PANELS[1:])
    advance = (confirmation and main['point'] >= .005 and main['shared_support_ci95'][0] > 0
               and min(main['leave_one_collection_out'].values()) > 0
               and all(summary[PRIMARY]['ndcg'] > summary[a]['ndcg'] for a in (*primary_controls,'original_rrf')))
    save(args.output, dict(rows=result,summary=summary,intervals=intervals,passes_gate=advance,
                          novel_positives=sum(r['novel_positives'] for r in result),
                          sha256=file_sha(args.predictions), label_sha256={d:file_sha(p) for d,p in paths.items()},
                          scope='crossfit-confirmation' if confirmation else 'discovery',
                          prompt_tokens={a:mean(r['input_tokens'][a] for r in result) for a in ('original','candidates')},
                          cost={k:v['cost'] for k,v in packet['runs'].items()}, paid_api_calls=0))
    print(summary,main,advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='stage',required=True)
    for mode,fn,paths in (
        ('prepare',prepare,('retrieval','factorial','discovery','assignment','archive','data-root','work','lock')),
        ('predict',predict,('lock','work','output')),
        ('score',evaluate,('predictions','data-root','output')),
    ):
        p = sub.add_parser(mode)
        for name in paths:
            p.add_argument('--'+name,type=Path,required=True)
        if mode=='predict':
            p.add_argument('--panels',nargs='+',choices=PANELS,required=True)
        p.set_defaults(run=fn)
    args = cli.parse_args()
    destination = args.lock if args.stage=='prepare' else args.output
    if destination.exists():
        cli.error('Use a fresh output path')
    args.run(args)


if __name__=='__main__':
    main()
