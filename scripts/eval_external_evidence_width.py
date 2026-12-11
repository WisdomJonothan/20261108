"""Run the same evidence reader at matched widths on independent retrieval tasks."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import PIN, WIDTHS, indexed, measurements, movements, votes_for_width
from audit_promotion_landing import external_labels
from audit_rejected_swap_evidence import read_documents
from check_head_release import label_bank
from conditional_residual_retrieval import file_sha, load, save
from eval_evidence_reasoner import select_evidence_pool
from eval_external_head_gate import DATASETS, SOURCE_LABELS
from ir_metrics import ndcg_at_k
from replay_incumbent_evidence import key
from score_query_fusion_ce import digest


ARMS = ('tuned', 'read14', 'read30', 'read60')
CONTRASTS = (('read60','read14'), ('read30','read14'), ('read60','read30'), ('read60','tuned'), ('read14','tuned'))


def shortlist(row):
    d, q = key(row)
    ranked = row['ranks']
    dense, tuned, zero = row['dense'], ranked['tuned'], ranked['zero']
    if any(len(order) != 100 for order in (dense,tuned,zero)) or len(set(dense)) != 100 or not (set(dense)==set(tuned)==set(zero)):
        raise ValueError(f'Expected a shared frozen top hundred for {d}/{q}')
    required = set(tuned[:10]) | set(zero[:10])
    candidates = required | set([doc for doc in dense if doc not in required][:60-len(required)])
    ordered = [doc for doc in dense if doc in candidates]
    priors = [{doc:-rank for rank,doc in enumerate(order,1)} for order in (tuned,zero)]
    prefix = select_evidence_pool(ordered,tuned[:10],priors,per_tier=2)
    docs = prefix + [doc for doc in ordered if doc not in prefix]
    if len(prefix) != 14 or len(set(prefix)) != 14 or len(docs) != len(set(docs)) or len(docs) != 60:
        raise ValueError(f'Failed to build exact nested shortlist for {d}/{q}')
    return dict(domain=d,qid=q,docs=docs,upstream=tuned[:10],pointwise=zero[:10],split='external',cohort=d)


def prepare(args):
    started = perf_counter()
    source = args.archive_dir/f'boundary_replication_{args.dataset}_rankings_20261203.json.gz'
    origin = args.archive_dir/'probe_bge_confirmation_lock_20261202.json'
    references = json.loads(origin.read_bytes())
    private = load(args.queries)
    corpus_hash = file_sha(args.corpus)
    if (digest(private['rows']) != private['query_sha256'] or private['query_sha256'] != references['query_sha256']
            or corpus_hash != references['datasets'][args.dataset]['fixed_corpus_sha256']):
        raise ValueError('Use the pinned independent corpus and reserved question texts')
    texts = indexed([r for r in private['rows'] if r['dataset']==args.dataset])
    base = indexed(load(source)['rows'])
    if set(r['qid'] for r in base.values()) != set(references['datasets'][args.dataset]['qids']):
        raise ValueError('Question IDs differ from the reserved panel lock')
    if len(base) != DATASETS[args.dataset] or base.keys() != texts.keys():
        raise ValueError('Pinned topics and ranking sources differ')
    records = [shortlist(base[q]) for q in sorted(base)]
    by_domain = defaultdict(set)
    for r in records:
        by_domain[r['domain']].update(r['docs'])
    documents = read_documents(args.corpus,set().union(*by_domain.values()))
    args.work.mkdir(parents=True,exist_ok=False)
    subsets = {}
    for domain, wanted in sorted(by_domain.items()):
        path = args.work/'corpus'/domain/'documents.jsonl'
        path.parent.mkdir(parents=True)
        with path.open('x',encoding='utf8',newline='\n') as stream:
            for doc in sorted(wanted):
                stream.write(json.dumps(dict(id=doc,content=documents[doc]),ensure_ascii=False)+'\n')
        subsets[domain] = file_sha(path)
    packet = args.work/'width-60.json'
    packet.write_text(json.dumps({'queries':[r | {'query':texts[key(r)]['query']} for r in records]},ensure_ascii=False),
                      encoding='utf8',newline='\n')
    rows = [r | dict(query_sha256=sha256(texts[key(r)]['query'].encode()).hexdigest()) for r in records]
    label_hash = references['datasets'][args.dataset]['source_sha256']
    save(args.output,dict(dataset=args.dataset,rows=rows,sources={p.name:file_sha(p) for p in (source,origin,args.queries)},
                          entire_corpus_sha256=corpus_hash,subset_sha256=subsets,manifest_sha256=file_sha(packet),
                          pinned_revision=PIN,labels_sha256=label_hash,prepare_cpu_seconds=perf_counter()-started))
    print(args.dataset,len(rows),len(documents),'document texts locked',flush=True)


def predict(args):
    lock = load(args.lock)
    if lock['pinned_revision'] != PIN or len(indexed(lock['rows'])) != DATASETS[lock['dataset']]:
        raise ValueError('Expected the locked original 4B reader comparison')
    bank, direct, cost = measurements(args.measurement,lock['rows'],60,split='external')
    if direct:
        raise ValueError('Use the physical three-stage inference result')
    rankings = []
    for row in lock['rows']:
        d,q = key(row)
        grades = bank[d,q]
        orders = {f'read{w}':votes_for_width(row,grades,w,False)[0] for w in WIDTHS}
        rankings.append(dict(domain=d,qid=q,docs=row['docs'],rankings={'tuned':row['upstream']} | orders,
                    tokens={str(w):sum(sum(grades[doc]['input_tokens']) for doc in row['docs'][:w]) for w in WIDTHS}))
    save(args.output,dict(dataset=lock['dataset'],rows=rankings,lock_sha256=file_sha(args.lock),cost=cost,
                          measurement_sha256=file_sha(args.measurement),corpus_sha256=lock['entire_corpus_sha256']))


def score(args):
    frozen = load(args.predictions)
    lock = load(args.lock)
    dataset = frozen['dataset']
    rows = frozen['rows']
    if (frozen['lock_sha256'] != file_sha(args.lock) or dataset != lock['dataset']
            or indexed(lock['rows']).keys() != indexed(rows).keys()
            or file_sha(args.external/SOURCE_LABELS[dataset]) != lock['labels_sha256']):
        raise ValueError('Predictions and original independent annotations must match the input lock')
    gold = label_bank(rows,None,args.external,dataset)
    reference,_,_ = external_labels(args.archive_dir,dataset)
    if gold != reference or gold.keys() != indexed(rows).keys():
        raise ValueError('Original annotations must reproduce the established evaluation population')
    groups, cluster, metrics = defaultdict(list), [], []
    for row in rows:
        d,q = key(row)
        j = gold[d,q]
        groups[d].append(len(metrics))
        cluster.append(dict(corpus_sha256=frozen['corpus_sha256'],positive_ids=sorted(j)))
        scores = {arm:ndcg_at_k(rank,j) for arm,rank in row['rankings'].items()}
        recall = {arm:len(j&set(rank))/len(j) for arm,rank in row['rankings'].items()}
        complete = {arm:j<=set(rank) for arm,rank in row['rankings'].items()}
        attributions = {f'{a}_vs_{b}':movements(row['rankings'][b],row['rankings'][a],j) for a,b in CONTRASTS}
        for a,b in CONTRASTS:
            observed = attributions[f'{a}_vs_{b}']
            if abs(sum(observed[t+'_ndcg'] for t in ('admission','departure','retained'))-(scores[a]-scores[b]))>1e-12:
                raise ValueError('Membership plus position accounting does not reproduce nDCG')
        metrics.append(dict(domain=d,qid=q,scores=scores,recall=recall,complete=complete,moves=attributions,
                            oracles={str(w):ndcg_at_k(sorted(j&set(row['docs'][:w])),j) for w in WIDTHS}))
    summary = {m:{arm:mean(mean(metrics[i][m][arm] for i in indices) for indices in groups.values())
                  for arm in (map(str,WIDTHS) if m=='oracles' else ARMS)} for m in ('scores','recall','complete','oracles')}
    pairs = [f'{a}_vs_{b}' for a,b in CONTRASTS]
    diffs = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in metrics])
    intervals = paired_intervals(cluster,[np.asarray(g) for g in groups.values()],diffs,list(groups),pairs)
    primary = intervals['estimates']['read60_vs_read14']
    passed = primary['point']>=.005 and primary['shared_support_ci95'][0]>0 and summary['scores']['read60']>summary['scores']['tuned']
    cost = frozen['cost'] | {'tokens_at_width':{str(w):mean(r['tokens'][str(w)] for r in rows) for w in WIDTHS}}
    save(args.output,dict(dataset=dataset,rows=metrics,summary=summary,intervals=intervals,meets_criterion=passed,
                          prediction_sha256=file_sha(args.predictions),cost=cost,paid_api_calls=0,new_scoring_gpu_seconds=0))
    print(dataset,summary['scores'],primary,passed,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for mode,flags in (('prepare',('archive-dir','queries','corpus','work')),('predict',('lock','measurement')),
                        ('score',('lock','predictions','archive-dir','external'))):
        cmd = modes.add_parser(mode)
        if mode == 'prepare':
            cmd.add_argument('--dataset',choices=DATASETS,required=True)
        for name in (*flags,'output'):
            cmd.add_argument('--'+name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    {'prepare':prepare,'predict':predict,'score':score}[args.mode](args)


if __name__=='__main__':
    main()
