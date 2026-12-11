"""Test a pointwise agreement check on small-margin first-place candidates."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed, measurements, votes_for_width
from audit_promotion_landing import external_labels
from check_head_release import label_bank
from conditional_residual_retrieval import file_sha, load, save
from eval_external_head_gate import SOURCE_LABELS
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import reciprocal
from score_query_fusion_ce import digest


MODES = ('maintained','relaxed','pointwise_guard')
SOURCES = {
    'reserve-109':'evidence_reading_width_109_three_pass_predictions_20261211.json.gz',
    'reserve-242':'evidence_reading_width_242_three_pass_predictions_20261212.json.gz',
}
WIDTH = 14


def key(r):
    return r['domain'],r['qid']


def policies(before,pointwise,grades,expected):
    fixed = head(before,pointwise,grades,True,.5)
    if fixed!=expected:
        raise ValueError('Original narrow consensus ranking did not reproduce')
    relaxed = fixed if fixed!=before else head(before,pointwise,grades,True,0.)
    guard = fixed
    if fixed==before and relaxed!=fixed:
        ranks = {doc:i for i,doc in enumerate(pointwise)}
        if ranks[relaxed[0]] < ranks.get(before[0],len(ranks)):
            guard = relaxed
    if not all(set(r)==set(before) for r in (guard,relaxed)):
        raise ValueError('Rescuing the head must keep the original ten')
    return dict(maintained=fixed,relaxed=relaxed,pointwise_guard=guard)


def freeze(args):
    begin = perf_counter()
    overlap_path = args.archive/'evidence_cohort_overlap_20261211.json.gz'
    archived = load(overlap_path)['rows']
    discovery = [r for r in archived if r['panel']=='holdout-186']
    blocked = {r['component'] for r in discovery}
    texts = {r['text_sha256'] for r in discovery}
    families = {(r['domain'],r['family']) for r in discovery}
    panels = {}
    sources = {overlap_path.name:file_sha(overlap_path)}
    for panel,name in SOURCES.items():
        p = args.archive/name
        packet = load(p)
        if packet['panel']!=panel or packet['direct_only']:
            raise ValueError('Require the locked three-stage evidence bank')
        aliases = indexed([r for r in archived if r['panel']==panel])
        if aliases.keys()!=indexed(packet['rows']).keys():
            raise ValueError('The TRAIN cohort archive changed')
        records = []
        for r in packet['rows']:
            item = aliases[key(r)]
            if item['component'] in blocked or item['text_sha256'] in texts or (r['domain'],item['family']) in families:
                continue
            votes = r['rankings']
            upstream,point = r['original_votes']
            before = reciprocal((upstream,votes['reasoned_14'],votes['verified_14'],point),60)
            ready = {doc:r['grades'][doc] for doc in r['docs'][:WIDTH]}
            records.append(dict(domain=r['domain'],qid=r['qid'],component=item['component'],
                                ranks=policies(before,point,ready,votes['consensus_14'])))
        if len(records)!={'reserve-109':109,'reserve-242':239}[panel]:
            raise ValueError('The headroom-disjoint TRAIN roster changed')
        panels[panel] = records
        sources[p.name] = file_sha(p)

    ext_lock = load(args.news_lock)
    ext_previous = load(args.news_predictions)
    if ext_previous['lock_sha256']!=file_sha(args.news_lock) or (
            ext_previous['measurement_sha256']!=file_sha(args.news_measurement)):
        raise ValueError('Independent news source lock changed')
    bank, direct, _ = measurements(args.news_measurement,ext_lock['rows'],60,split='external')
    if direct:
        raise ValueError('Independent replay needs reasoned grades')
    expected = indexed(ext_previous['rows'])
    if expected.keys()!=indexed(ext_lock['rows']).keys() or len(expected)!=42:
        raise ValueError('Unexpected independent news roster')
    news = []
    for r in ext_lock['rows']:
        grade = bank[key(r)]
        _,reasoned,verified = votes_for_width(r,grade,WIDTH,False)
        before = reciprocal((r['upstream'],reasoned,verified,r['pointwise']),60)
        available = {d:grade[d] for d in r['docs'][:WIDTH]}
        news.append(dict(domain=r['domain'],qid=r['qid'],corpus_sha256=ext_lock['entire_corpus_sha256'],
                         ranks=policies(before,r['pointwise'],available,expected[key(r)]['rankings']['read14'])))
    panels['multihop_news'] = news
    sources.update({p.name:file_sha(p) for p in (args.news_lock,args.news_predictions)})
    sources['news-measurement:reasoned-60.json'] = file_sha(args.news_measurement)
    save(args.output,dict(panels=panels,sha256=digest(panels),source_sha256=sources,
                          news_labels_sha256=ext_lock['labels_sha256'],
                          freeze_seconds=perf_counter()-begin,model_calls=0,input_tokens=0,gpu_seconds=0))


def metrics(rows,j,external):
    groups, clusters, scored = defaultdict(list),[],[]
    for r in rows:
        d,q = key(r)
        gold = j[d,q] if external else j[d][q]
        rank = r['ranks']
        vals = {a:ndcg_at_k(r,gold) for a,r in rank.items()}
        groups[d].append(len(scored))
        if external:
            clusters.append(dict(corpus_sha256=r['corpus_sha256'],positive_ids=sorted(gold)))
        scored.append(dict(domain=d,qid=q,ndcg=vals,changes={
            a:int(rank[a][0] in gold)-int(rank['maintained'][0] in gold) for a in MODES[1:]},
                          swapped={a:rank[a]!=rank['maintained'] for a in MODES[1:]}))
    comparisons = (('relaxed','maintained'),('pointwise_guard','maintained'),('pointwise_guard','relaxed'))
    names = [f'{a}_vs_{b}' for a,b in comparisons]
    matrix = np.asarray([[r['ndcg'][a]-r['ndcg'][b] for a,b in comparisons] for r in scored])
    intervals = paired_intervals(clusters if external else rows,[np.asarray(v) for v in groups.values()],
                                 matrix,list(groups),names,
                                 None if external else [r['component'] for r in rows])
    return dict(n=len(rows),domains=len(groups),macro={arm:mean(mean(scored[i]['ndcg'][arm] for i in g)
                        for g in groups.values()) for arm in MODES},intervals=intervals,
                first_place={a:dict(swaps=sum(r['swapped'][a] for r in scored),
                                    corrected=sum(r['changes'][a]>0 for r in scored),
                                    displaced=sum(r['changes'][a]<0 for r in scored)) for a in MODES[1:]},
                rows=scored)


def score(args):
    began = perf_counter()
    frozen = load(args.predictions)
    if frozen['sha256']!=digest(frozen['panels']):
        raise ValueError('The frozen ranking inputs changed')
    label_path = args.external/SOURCE_LABELS['multihop_news']
    news = frozen['panels']['multihop_news']
    if file_sha(label_path)!=frozen['news_labels_sha256']:
        raise ValueError('Independent news judgments changed')
    news_gold = label_bank(news,None,args.external,'multihop_news')
    old_gold,_,_ = external_labels(args.archive,'multihop_news')
    if news_gold!=old_gold:
        raise ValueError('Independent reference judgments did not reproduce')
    labels = {d:load_qrels(args.data_root/d/'qrels_train.txt')
              for d in {r['domain'] for p in SOURCES for r in frozen['panels'][p]}}
    panels = {p:metrics(frozen['panels'][p],labels,False) for p in SOURCES}
    panels['multihop_news'] = metrics(news,news_gold,True)
    main = panels['reserve-242']['intervals']['estimates']['pointwise_guard_vs_maintained']
    advance = main['point']>=.005 and main['shared_support_ci95'][0]>0 and min(
        main['leave_one_collection_out'].values())>0
    save(args.output,dict(panels=panels,advance=advance,prediction_sha256=file_sha(args.predictions),
                          cost=dict(freeze_seconds=frozen['freeze_seconds'],score_seconds=perf_counter()-began,
                                    model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    for panel,r in panels.items():
        print(panel,r['macro'],r['first_place'],flush=True)
    print('advance',advance,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode',required=True)
    for name,fn,flags in (
        ('freeze',freeze,('archive','news-lock','news-predictions','news-measurement')),
        ('score',score,('predictions','data-root','archive','external')),
    ):
        p = sub.add_parser(name)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
        p.set_defaults(run=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)
