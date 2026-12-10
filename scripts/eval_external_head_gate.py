"""Move the same text-judged nominee to two ranks on independent retrieval panels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import promote
from audit_head_evidence_gate import approves, winners
from build_maintained_shortlists import read_text
from check_head_release import label_bank
from conditional_residual_retrieval import load as load_gz, save
from eval_conditional_score_fusion import allocate
from expand_actions3 import B
from score_anchor_inference import file_sha, load, write_checkpoint
from score_specialist_shortlists import evidence


DATASETS = {'multihop_news': 42, 'musique': 192}
SOURCE_LABELS = {'multihop_news':'news-queries.json', 'musique':'musique-dev.jsonl'}
ARMS = ('current','always_1','always_3','generic_1','generic_3','temporal_1','temporal_3')
CONTRASTS = (('temporal_1','generic_1'), ('temporal_3','generic_3'), ('generic_1','current'),
             ('temporal_1','current'), ('generic_3','current'), ('temporal_3','current'),
             ('generic_3','generic_1'), ('temporal_3','temporal_1'))


def key(row):
    return row['domain'], row['qid']


def nominations(archive, dataset):
    results = []
    for row in load_gz(archive)['rows']:
        base, zero = (row['ranks'][name] for name in ('tuned','zero'))
        positions = {doc: index for index,doc in enumerate(base)}
        if len(base)!=100 or len(positions)!=100 or set(base)!=set(zero):
            raise ValueError(f'The released candidate pools do not agree for {key(row)}')
        candidate = next((doc for i,doc in enumerate(zero[:10]) if positions[doc] >= 3 and positions[doc]>i), None)
        results.append(dict(domain=row['domain'], qid=row['qid'], incumbent=base[0], challenger=candidate,
                            before=base[:10], tuned_position=None if candidate is None else positions[candidate]+1))
    if len(results)!=DATASETS[dataset] or len({key(x) for x in results})!=len(results):
        raise ValueError('Unexpected external question count or repeated ID')
    return sorted(results,key=key)


def prepare(args):
    selected = nominations(args.archive,args.dataset)
    queries = {key(row):row['query'] for row in load_gz(args.query_inputs)['rows']}
    if queries.keys()!={key(row) for row in selected}:
        raise ValueError('Saved queries and frozen rankings must cover the same questions')
    proposals = [{k:row[k] for k in ('domain','qid','incumbent','challenger')} for row in selected if row['challenger']]
    if not proposals:
        raise ValueError('The fixed rule finds no nominations')
    docs = read_text(args.corpus,{row[k] for row in proposals for k in ('incumbent','challenger')})
    private_rows = []
    for row in proposals:
        query = queries[key(row)]
        vocab = B.terms(query)
        action = dict(incumbent=row['incumbent'], challenger=row['challenger'],
                      inc_text=evidence(docs[row['incumbent']],vocab,'dispersed'),
                      ch_text=evidence(docs[row['challenger']],vocab,'dispersed'))
        private_rows.append(row | dict(query=query,actions=[action]))
    sha = file_sha(args.archive)
    write_checkpoint(args.fixture,dict(rows=private_rows,prior_sha256=sha))
    write_checkpoint(args.output,dict(dataset=args.dataset,rows=proposals,prior_sha256=sha,
                                     source_rows=selected,fixture_sha256=file_sha(args.fixture),
                                     query_input_sha256=file_sha(args.query_inputs),corpus_sha256=file_sha(args.corpus)))
    print(args.dataset, len(proposals),'proposals of',len(selected),flush=True)


def ndcg(ranking, positive):
    from ir_metrics import ndcg_at_k

    return ndcg_at_k(ranking,positive)


def measure(args):
    locked, scores = load(args.lock),load(args.predictions)
    if (locked['dataset']!=args.dataset or locked['prior_sha256']!=file_sha(args.archive)
            or file_sha(args.lock)!=scores['lock_sha256'] or not scores['pinned']):
        raise ValueError('Expected the pinned 4B output on the frozen external inputs')
    source = nominations(args.archive,args.dataset)
    if source!=locked['source_rows']:
        raise ValueError('Reconstructed rankings do not match the frozen input')
    text = {key(row):row for row in scores['rows']}
    expected = {key(row):row for row in locked['rows']}
    if text.keys()!=expected.keys() or any(any(text[q][k]!=v for k,v in a.items()) for q,a in expected.items()):
        raise ValueError('Text predictions do not cover exactly the frozen proposals')
    reference = load(args.label_lock)['datasets'][args.dataset]['source_sha256']
    if file_sha(args.external/SOURCE_LABELS[args.dataset])!=reference:
        raise ValueError('Use the original fixed external annotation files')
    gold = label_bank(source,None,args.external,args.dataset)
    rows = []
    actions = {p:Counter() for p in ('generic','temporal')}
    for row in source:
        q = key(row)
        positive = gold[q]
        before = row['before']
        pair = text.get(q)
        choices = dict(current=before)
        accepted = {mode:bool(pair and approves(pair[mode])) for mode in actions}
        for rank in (1,3):
            move = promote(before,row['challenger'],rank-1) if pair else before
            choices[f'always_{rank}'] = move
            for mode in actions:
                choices[f'{mode}_{rank}'] = move if accepted[mode] else before
        metrics = {name:dict(ndcg=ndcg(ranking,positive), recall=len(set(ranking)&positive)/len(positive),
                             complete=int(positive<=set(ranking))) for name,ranking in choices.items()}
        if pair:
            for mode, stats in actions.items():
                agreed = winners(pair[mode])
                stats.update(proposals=1, agreed=int(agreed[0]==agreed[1]), approved=int(accepted[mode]))
                for rank in (1,3):
                    difference = metrics[f'{mode}_{rank}']['ndcg']-metrics['current']['ndcg']
                    stats.update({f'helpful_{rank}': int(difference>1e-12), f'harmful_{rank}':int(difference<-1e-12)})
        rows.append(dict(domain=q[0],qid=q[1],candidate=row['challenger'],ranks=choices,metrics=metrics,
                         positive_ids=sorted(positive),corpus_sha256=locked['corpus_sha256'],
                         effects={a:allocate(before,rank,positive) for a,rank in choices.items()}))
    domains = sorted({r['domain'] for r in rows})
    groups = [np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    metric_names = ('ndcg','recall','complete')
    values = np.array([[r['metrics'][after][m]-r['metrics'][before][m]
                        for after,before in CONTRASTS for m in metric_names] for r in rows])
    names = [f'{after}_vs_{before}_{m}' for after,before in CONTRASTS for m in metric_names]
    summary = {arm:{m:float(np.mean([np.mean([rows[i]['metrics'][arm][m] for i in g]) for g in groups]))
                    for m in metric_names} for arm in ARMS}
    attribution = {arm:np.mean([np.mean([rows[i]['effects'][arm] for i in g],axis=0) for g in groups],axis=0).tolist()
                   for arm in ARMS}
    intervals = paired_intervals(rows,groups,values,domains,names)
    save(args.output,dict(dataset=args.dataset,queries=len(rows),action_counts=actions,metrics=summary,
                          attribution=attribution,intervals=intervals,rows=rows,
                          lock_sha256=file_sha(args.lock),prediction_sha256=file_sha(args.predictions)))
    print(args.dataset,actions,summary,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='step',required=True)
    prep, evaluate = [modes.add_parser(step) for step in ('prepare','evaluate')]
    for parser, names in ((prep,('archive','query-inputs','corpus','fixture','output')),
                          (evaluate,('archive','lock','predictions','label-lock','external','output'))):
        parser.add_argument('--dataset',choices=DATASETS,required=True)
        for name in names:
            parser.add_argument(f'--{name}',required=True,type=Path)
    args = cli.parse_args()
    if args.output.exists() or (args.step=='prepare' and args.fixture.exists()):
        cli.error('Use fresh output paths')
    (prepare if args.step=='prepare' else measure)(args)


if __name__ == '__main__':
    main()
