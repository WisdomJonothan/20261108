"""Compare one cached pointwise vote with the direct reader on frozen wide candidates."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import indexed, movements
from audit_reserve_evidence_slots import old_ballot
from conditional_residual_retrieval import file_sha, load, save
from eval_evidence_reasoner import shared_prefix_scale
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_evidence_ranking_consensus import reciprocal
from replay_incumbent_evidence import key


ARMS = ('direct', 'duplicate_existing', 'specialist', 'yuanbao')
ARCHIVE = 'near-adapter-reserve-20261126.tar.gz'
DIRECT = 'evidence_reading_width_109_direct_predictions_20261211.json.gz'
PRIOR = 'wide_reader_position_prior_predictions_20261211.json.gz'


def build(source, specialist, yuanbao):
    docs = source['docs']
    if len(docs) != 60 or not set(docs)==specialist.keys()==yuanbao.keys():
        raise ValueError(f'Changed candidates on {key(source)}')
    prior = shared_prefix_scale(1 / np.log2(np.arange(len(docs))+2))
    grades = [source['grades'][d]['direct'] for d in docs]
    scores = dict(direct=grades,specialist=[specialist[d] for d in docs],yuanbao=[yuanbao[d] for d in docs])

    def top(values):
        return [docs[i] for i in np.argsort(-np.asarray(values),kind='stable')[:10]]

    raw = {name:top(values) for name,values in scores.items()}
    reader = {name:top(shared_prefix_scale(values)+prior) for name,values in scores.items()}
    first, pointwise = source['original_votes']
    reader['duplicate_existing'] = pointwise
    final = {a:reciprocal([first, reader['direct'], reader[a], pointwise], 60) for a in ARMS}
    if final['direct'] != source['rankings']['consensus_60'] or reader['direct'] != source['rankings']['reasoned_60']:
        raise ValueError('The archived direct-only consensus did not reproduce')
    return dict(domain=source['domain'],qid=source['qid'],docs=docs,raw=raw,ballots=reader,rankings=final,
                direct_grades=grades,narrow=source['rankings']['consensus_14'])


def freeze(archive, output):
    start = perf_counter()
    direct = load(archive/DIRECT)
    prior = indexed(load(archive/PRIOR)['rows'])
    path = archive/ARCHIVE
    specialist = old_ballot(path,r'old-pointwise(?:-p\d)?','77d193c791ed757ca307ee72715aa132723da912')
    yuanbao = old_ballot(path,r'old-junior','0101299a7937a016848d8d55b092f6e31cfa312d')
    rows = indexed(direct['rows'])
    if not (direct['direct_only'] and len(rows)==109 and rows.keys()==prior.keys()==specialist.keys()==yuanbao.keys()):
        raise ValueError('Expected the complete matched 109-query discovery panel')
    frozen = []
    for q,row in rows.items():
        observed = build(row,specialist[q],yuanbao[q])
        if observed['raw']['direct'] != prior[q]['evidence_ballots']['grade_only']:
            raise ValueError(f'Grade-only reference does not replay on {q}')
        frozen.append(observed)
    save(output,dict(rows=frozen,sources={p:file_sha(archive/p) for p in (ARCHIVE,DIRECT,PRIOR)},
                     cpu_freeze_seconds=perf_counter()-start))


def positive_paths(row, positive):
    docs = row['docs']
    available = (positive & set(docs[14:])) - set(row['narrow'])
    stats = []
    for i,doc in enumerate(docs):
        if doc not in available:
            continue
        grade = row['direct_grades'][i]
        greater = sum(v>grade for v in row['direct_grades'])
        equal = row['direct_grades'].count(grade)
        status = 'raw_top_ten' if doc in row['raw']['direct'] else 'below_cutoff' if greater>=10 else 'cutoff_tie'
        if status=='cutoff_tie' and greater+equal<=10:
            raise ValueError('Missing grade is outside the declared cutoff tie')
        stats.append(dict(doc=doc,strictly_higher_direct_grades=greater,equal_direct_grades=equal,direct_status=status,
                          raw={s:doc in rank for s,rank in row['raw'].items()},
                          ballots={a:doc in rank for a,rank in row['ballots'].items()},
                          final={a:doc in rank for a,rank in row['rankings'].items()}))
    return stats


def score(archive, data, predictions, output):
    start = perf_counter()
    frozen = load(predictions)
    if any(file_sha(archive/p) != digest for p,digest in frozen['sources'].items()):
        raise ValueError('The source runs changed after freezing ranks')
    paths = {d: data/d/'qrels_train.txt' for d in sorted({r['domain'] for r in frozen['rows']})}
    labels = {d:load_qrels(p) for d,p in paths.items()}
    groups, outcomes, clusters = defaultdict(list), [], []
    for i,row in enumerate(frozen['rows']):
        d,q = key(row)
        positive = labels[d][q]
        groups[d].append(i)
        scores = {a:ndcg_at_k(rank,positive) for a,rank in row['rankings'].items()}
        changes = {a:movements(row['rankings']['direct'],rank,positive) for a,rank in row['rankings'].items()}
        for a,terms in changes.items():
            if abs(sum(terms[k] for k in ('admission_ndcg','departure_ndcg','retained_ndcg'))-(scores[a]-scores['direct']))>1e-12:
                raise ValueError(f'Rank attribution mismatch for {d}/{q}/{a}')
        outcomes.append(dict(domain=d,qid=q,scores=scores,changes=changes,positives=positive_paths(row,positive)))
        clusters.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(positive))]))
    blocks = [np.asarray(ids) for ids in groups.values()]
    matrix = np.array([[r['scores'][a] for a in ARMS] for r in outcomes])
    macro = dict(zip(ARMS,np.mean([matrix[g].mean(axis=0) for g in blocks],axis=0).tolist(),strict=True))
    intervals = paired_intervals(clusters,blocks,matrix[:,1:]-matrix[:,:1],list(groups),[a+'_vs_direct' for a in ARMS[1:]])
    primary = intervals['estimates']['yuanbao_vs_direct']
    advance = primary['point']>=.010 and primary['shared_support_ci95'][0]>0 and primary['leave_one_collection_out']['genealogy']>0
    points = [p for row in outcomes for p in row['positives']]
    status_counts = Counter(p['direct_status'] for p in points)
    missed = [p for p in points if not p['raw']['direct'] and not p['ballots']['direct']]
    recovered = {field:{name:sum(p[field][name] for p in missed) for name in points[0][field]}
                 for field in ('raw','ballots','final')}
    save(output,dict(scores=macro,intervals=intervals,rows=outcomes,primary_advance=advance,
                     paths=dict(available=len(points),direct_status=dict(status_counts),missed_by_both=len(missed),recovered=recovered,
                                final={a:sum(p['final'][a] for p in points) for a in ARMS}),
                     labels={d:file_sha(p) for d,p in paths.items()},prediction_sha256=file_sha(predictions),
                     cpu_score_seconds=perf_counter()-start,model_calls=0,input_tokens=0,gpu_seconds=0,paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage',required=True)
    for stage,extra in (('freeze',()),('score',('data','predictions'))):
        sub = stages.add_parser(stage)
        for flag in ('archive','output',*extra):
            sub.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage=='freeze':
        freeze(args.archive,args.output)
    else:
        score(args.archive,args.data,args.predictions,args.output)


if __name__=='__main__':
    main()
