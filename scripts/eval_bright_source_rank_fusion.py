"""Apply the frozen source-rank fusion policy to BRIGHT without model inference."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from eval_source_rank_fusion import PRIMARY, order_pool
from ir_metrics import ndcg_at_k
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


def predict(args):
    start, cpu = perf_counter(), process_time()
    rows, lineage = [], {}
    for domain in DOMAINS:
        folder = args.work/domain
        archived = args.archive/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        old = load(archived)
        retrieval = load(folder/'retrieval.json.gz')
        tuned = load(folder/'ce-tuned.private.json.gz')
        if (digest(old['rows']) != old['sha256'] or digest(retrieval['rows']) != old['retrieval_sha256']
                or digest(tuned['rows']) != old['score_sha256']['tuned']
                or tuned['model_sha256'] != old['model_sha256']['tuned']):
            raise ValueError(f'Archived BRIGHT lineage differs in {domain}')
        profile = json.loads((folder/'document-profile.json').read_text(encoding='utf-8'))
        corpus_sha = profile['signature']['corpus_sha256']
        lineage[domain] = dict(rankings_sha256=file_sha(archived), model_sha256=tuned['model_sha256'],
                               corpus_sha256=corpus_sha, scores=tuned['row_sha256'])
        for r,s in zip(retrieval['rows'],tuned['rows'],strict=True):
            if r['domain'] != domain or r['qid'] != s['qid'] or r['docs'] != s['docs']:
                raise ValueError('BRIGHT candidates and CE outputs differ')
            base, alternate = (r['pools'][a] for a in ('frozen','adapted'))
            fixed = set(base[:80])
            pool = [*base[:80], *[d for d in alternate if d not in fixed][:20]]
            bank = dict(zip(s['docs'],s['documents'],strict=True))
            if len(set(base)) != 100 or len(set(pool)) != 100 or not set(pool) <= bank.keys():
                raise ValueError('Unequal or unscored BRIGHT candidate budget')
            source = {d:i for i,d in enumerate(alternate,1)}
            logits = {d:v['score'] for d,v in bank.items()}
            if not all(isfinite(value) for value in logits.values()):
                raise ValueError('Non-finite archived BRIGHT score')
            ranks = order_pool(pool,logits,source,base)
            ranks['original_rrf'] = order_pool(base,logits,{},base)['slot_rrf']
            inputs = {name:{k:sum(bank[d][k] for d in docs) for k in ('model_inputs','input_tokens')}
                      for name,docs in (('original',base),('candidates',pool))}
            rows.append(dict(domain=domain,qid=r['qid'],original=base,candidates=pool,ranks=ranks,inputs=inputs))
    if len(rows)!=1384 or len({(r['domain'],r['qid']) for r in rows})!=1384:
        raise ValueError('Expected all official BRIGHT questions on 12 corpora')
    save(args.output,dict(rows=rows,sha256=digest(rows),lineage=lineage,cost=dict(
        wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
        model_calls=0,input_tokens=0,generated_tokens=0,gpu_seconds=0,paid_api_calls=0)))
    print('Frozen BRIGHT predictions for',len(rows),'questions',flush=True)


def summarize(rows):
    groups = [np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in DOMAINS]
    arms = list(rows[0]['ndcg'])
    baseline = 'slot_rrf'
    compare = [arm for arm in arms if arm!=baseline]
    keys = [f'{arm}_vs_slot' for arm in compare]
    delta = np.asarray([[r['ndcg'][a]-r['ndcg'][baseline] for a in compare] for r in rows])
    intervals = paired_intervals(rows,groups,delta,DOMAINS,keys)
    macro = lambda get:mean(mean(get(rows[i]) for i in g) for g in groups)
    summary = {a:dict(ndcg=macro(lambda r:r['ndcg'][a]),counts={m:sum(r['movement'][a][m] for r in rows)
                      for m in ('entrants','departures','new_source_positives_top10')},
                      macro_movement={m:macro(lambda r:r['movement'][a][m])
                                      for m in ('admission_ndcg','departure_ndcg','retained_ndcg')})
               for a in arms}
    return dict(n=len(rows),summary=summary,intervals=intervals,
                novel_positives=sum(r['novel_positives'] for r in rows))


def evaluate(args):
    import pyarrow.parquet as pq

    predictions = load(args.predictions)
    if predictions['sha256'] != digest(predictions['rows']):
        raise ValueError('Frozen BRIGHT predictions changed')
    overlap = json.loads((args.archive/'bright_query_shingle_overlap_20261202.json').read_text(encoding='utf-8'))
    excluded_queries = {(r['bright_domain'],r['bright_qid']) for r in overlap['matches']}
    sources = json.loads((args.archive/'bright_full_pipeline_sources_20261202.json').read_text(encoding='utf-8'))
    expected = {r['domain']:r['sha256'] for r in sources['sources'] if r['kind']=='examples'}
    per_domain = defaultdict(list)
    for r in predictions['rows']:
        per_domain[r['domain']].append(r)
    rows = []
    for domain in DOMAINS:
        path = args.work/domain/'examples.private.parquet'
        if file_sha(path)!=expected[domain]:
            raise ValueError('Official BRIGHT source changed')
        table = pq.read_table(path, columns=['id','gold_ids','excluded_ids']).to_pylist()
        labels = {str(r['id']):r for r in table}
        for row in per_domain[domain]:
            qid = str(row['qid'])
            target = labels[qid]
            pos = set(target['gold_ids'])
            blocked = set(target['excluded_ids'] or [])
            pool = set(row['candidates'])
            base = set(row['original'])
            if blocked & (pool | base):
                raise ValueError('BRIGHT candidate contains a publisher-excluded document')
            ranks = row['ranks']
            extra = (pool-base) & pos
            trace = {arm:movements(ranks['slot_rrf'],rank,pos) | {
                'new_source_positives_top10':len(extra & set(rank))} for arm,rank in ranks.items()}
            rows.append(dict(domain=domain,qid=qid,positive_ids=sorted(pos),
                             corpus_sha256=predictions['lineage'][domain]['corpus_sha256'],
                             overlap=(domain,qid) in excluded_queries,ndcg={a:ndcg_at_k(x,pos) for a,x in ranks.items()},
                             movement=trace,novel_positives=len(extra)))
    clean = [r for r in rows if not r['overlap']]
    if len(clean)!=1377:
        raise ValueError('Expected the frozen seven-query lexical overlap screen')
    full, clean_summary = summarize(rows), summarize(clean)
    advance = all(x['intervals']['estimates'][f'{PRIMARY}_vs_slot']['shared_support_ci95'][0]>0
                  and x['intervals']['estimates'][f'{PRIMARY}_vs_slot']['point']>=.005
                  for x in (full,clean_summary))
    costs = {a:{k:mean(r['inputs'][a][k] for r in predictions['rows']) for k in ('model_inputs','input_tokens')}
             for a in ('original','candidates')}
    save(args.output, dict(scope='Independent BRIGHT fixed-pool, no RETECO competition inputs',
                          full=full,overlap_removed=clean_summary,passes_transfer_gate=advance,
                          rows=[{k:v for k,v in r.items() if k!='positive_ids'} for r in rows],
                          prediction_sha256=file_sha(args.predictions),
                          cost=predictions['cost'],logical_archived_cost=costs))
    print('BRIGHT',full['intervals']['estimates'][f'{PRIMARY}_vs_slot'],advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode', required=True)
    for name,fn,extra in (('predict',predict,()),('score',evaluate,('predictions',))):
        cmd = sub.add_parser(name)
        for flag in ('work','archive','output',*extra):
            cmd.add_argument('--'+flag,type=Path,required=True)
        cmd.set_defaults(run=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)


if __name__=='__main__':
    main()
