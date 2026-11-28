"""Adapt independent corpus releases to the frozen RETECO scoring interfaces."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from eval_balanced_evidence_pairs import BM25, external, metric, qrels
from eval_reference_or_depth import contrast
from eval_event_date_windows import write_gz
from lib_reteco import read_trec_run, write_trec_run
from replay_question_contrast_head import digest


SETS = ('multihop_news', 'musique')


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {}
    for name in SETS:
        corpus, selection = external(args.external, name, 112)
        counts = {}
        rows = []
        for q in selection:
            group = q['group']
            counts[group] = counts.get(group,0)+1
            if counts[group]>96:
                rows.append(q)
        if len(rows)!=48:
            raise ValueError('Expected the next 16 queries in each stratum')
        target = args.output / 'data' / 'track1_tempo' / name
        target.mkdir(parents=True)
        ids = sorted(corpus)
        with (target/'documents.jsonl').open('x',encoding='utf-8') as out:
            for d in ids:
                out.write(json.dumps({'id':d,'content':corpus[d]},ensure_ascii=False)+'\n')
        with (target/'examples_transfer.jsonl').open('x',encoding='utf-8') as out:
            for row in rows:
                out.write(json.dumps({'id':row['qid'],'query':row['query']},ensure_ascii=False)+'\n')
        start = perf_counter()
        index = BM25([corpus[d] for d in ids])
        setup = perf_counter()-start
        traced = []
        ranking = {}
        for row in rows:
            start = perf_counter()
            ranking[row['qid']] = [(ids[i], float(-j)) for j,i in enumerate(index.top(row['query']))]
            traced.append(perf_counter()-start)
        write_trec_run(args.output/f'{name}-bm25.trec', ranking, tag='external-bm25')
        plan[name] = {'corpus_documents':len(corpus), 'topic_manifest':[{'qid':r['qid'],'group':r['group']} for r in rows],
                      'bm25_index_seconds':setup, 'bm25_query_seconds':sum(traced)/len(traced)}
    with (args.output/'transfer-plan.json').open('x',encoding='utf-8') as out:
        json.dump(plan,out,indent=2)


def score(args):
    from collections import defaultdict
    from statistics import mean

    sources = ('bm25','dense','tuned_ce','tuned_fusion','zero_ce','zero_fusion')
    plan = json.loads((args.runs/'transfer-plan.json').read_text(encoding='utf-8'))
    data = {}
    for name in SETS:
        arms = {a:read_trec_run(args.runs/f'{name}-{a}.trec') for a in sources}
        topics = plan[name]['topic_manifest']
        keys = {r['qid'] for r in topics}
        if any(r.keys()!=keys for r in arms.values()):
            raise ValueError(f'{name} is missing query scores')
        rows = []
        for meta in topics:
            q = meta['qid']
            ranks = {m:[d for _,_,d in r[q]] for m,r in arms.items()}
            domain = set(ranks['dense'])
            if len(domain)!=100 or any(len(ranks[a])!=100 or set(ranks[a])!=domain for a in sources[2:]):
                raise ValueError(f'{q} changed the canonical dense candidate set')
            rows.append(meta | {'rankings':ranks})
        frozen = digest(rows)
        eligible = qrels(args.external,None,name,rows)
        groups = defaultdict(list)
        for row in rows:
            rel = eligible[row['qid']]
            row['metrics'] = {a:metric(r,rel) for a,r in row['rankings'].items()}
            row['dense_recall100'] = len(set(row['rankings']['dense'])&rel)/len(rel)
            groups[row['group']].append(row)
        group_scores = {g:{a:{m:mean(r['metrics'][a][m] for r in rs)
                              for m in ('ndcg10','recall2','recall3','complete2')} for a in sources}
                        for g,rs in groups.items()}
        macro = {a:{m:mean(group_scores[g][a][m] for g in groups)
                    for m in ('ndcg10','recall2','recall3','complete2')} for a in sources}
        profiles = {suffix:json.loads((args.runs/f'{name}-{suffix}.profile.json').read_text(encoding='utf-8'))
                    for suffix in ('dense','tuned_ce','zero_ce')}
        counts = profiles['dense']['by_stage']
        if counts['docs']['model_inputs'] != plan[name]['corpus_documents'] or counts['queries']['model_inputs'] != len(rows):
            raise ValueError('Dense model-input accounting changed')
        work = {}
        for suffix in ('tuned_ce','zero_ce'):
            meta = json.loads((args.runs/f'{name}-{suffix}.meta.json').read_text(encoding='utf-8'))
            by = profiles[suffix]['by_stage']['rerank']
            if meta['pairs_scored'] != by['model_inputs'] or meta['queries'] != len(rows) or meta['missing_docs']:
                raise ValueError('Reranker stage was incomplete')
            online = meta['mean_ms_per_query']/1000
            work[suffix] = {'mean_window_model_seconds':online,
                            'mean_including_model_load_seconds':profiles[suffix]['total_seconds']/len(rows),
                            'model_inputs_per_query':by['model_inputs']/len(rows),
                            'batches_per_query':by['forward_batches']/len(rows),
                            'prompt_tokens_per_query':by['input_tokens']/len(rows),
                            'allocated_peak_mib':by['peak_allocated_mib'],
                            'window_model_tokens_per_second':by['input_tokens']/(len(rows)*online),
                            'gpu_hours_per_1000_window_model':online*1000/3600}
        data[name] = {'rank_hash':frozen, 'groups':group_scores, 'macro':macro,'telemetry':profiles,'cost':work,
                      'mean_dense_recall100':mean(r['dense_recall100'] for r in rows),
                      'effects':{a:contrast(groups,'tuned_fusion',a,'ndcg10') for a in ('dense','zero_fusion','bm25')},
                      'plan':plan[name],'per_query':rows}
        print(name,{a:round(v['ndcg10'],6) for a,v in macro.items()},flush=True)
    write_gz(args.output,data)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest='command',required=True)
    prep = mode.add_parser('prepare')
    eval_step = mode.add_parser('evaluate')
    eval_step.add_argument('--runs',type=Path,required=True)
    for stage in (prep,eval_step):
        stage.add_argument('--external',type=Path,required=True)
        stage.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a new output path.')
    (prepare if args.command=='prepare' else score)(args)


if __name__ == '__main__':
    main()
