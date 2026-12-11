"""Select a two-document context that represents evidence in nine retained results."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import log
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_promotion_landing import EXTERNAL, external_labels
from audit_retained_evidence_pair import query_limit
from audit_swap_step_coverage import coverage
from benchmark_pairwise_replacement_v2 import passages, strip_html, terms
from build_maintained_shortlists import read_text
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from replay_incumbent_evidence import grade
from replay_marginal_fusion_weights import prepare
from score_anchor_inference import load as load_json


NATIVE = ('reserve-109','reserve-242')
ARMS = ('first','grade','term_union','raw_clause','normalized_clause')


def key(row):
    return row['domain'],row['qid']


def choices(query, retained, texts, signals):
    if len(retained)!=9 or len(set(retained))!=9 or not set(retained)<=signals.keys():
        raise ValueError('Each query needs nine distinct retained documents with relevance signals')
    vocab = terms(query)
    windows = [passages(texts[d],vocab)[0] for d in retained]
    words = [terms(w) & vocab for w in windows]
    frequency = Counter(w for window in words for w in window)
    idf = {w:1+log(10/(1+frequency[w])) for w in vocab}
    clauses = [terms(part) for part in re.split(r'(?<=[.?!;])\s+', query)]
    clauses = [c for c in clauses if len(c)>=3] or [vocab]
    likelihood = np.array([signals[d] for d in retained],dtype=float)
    if not np.isfinite(likelihood).all():
        raise ValueError('Evidence signals must be finite')
    strength = np.array([1-sum(other>score for other in likelihood)/9 for score in likelihood])
    clause_weights = [sum(idf[w] for w in sorted(c)) for c in clauses]
    support = np.array([[sum(idf[w] for w in sorted(window & clause))/den if den else 0.
                         for clause,den in zip(clauses,clause_weights,strict=True)] for window in words])
    evidence = support*strength[:,None]
    maximum = evidence.max(axis=0)
    options = tuple(combinations(range(9),2))

    def pair_scores(pair):
        i,j = pair
        combined = np.maximum(evidence[i],evidence[j])
        active = maximum>0
        prior = strength[i]+strength[j]
        return dict(grade=prior,term_union=sum(idf[w] for w in sorted(words[i] | words[j])),
                    raw_clause=float(combined.mean()),
                    normalized_clause=float((combined[active]/maximum[active]).mean()) if active.any() else 0.)

    scores = {pair: pair_scores(pair) for pair in options}
    chosen = {'first': (0,1)} | {arm: max(options,key=lambda pair:(scores[pair][arm],scores[pair]['grade'])) for arm in ARMS[1:]}
    return dict(pairs={arm:[retained[k] for k in pair] for arm,pair in chosen.items()},
                words={arm:sum(len(windows[k].split()) for k in pair) for arm,pair in chosen.items()},
                clause_count=len(clauses), active_clauses=int((maximum>0).sum()))


def make_row(row, query, texts, signals, before, offers):
    retained = before[:7]+before[8:]
    return dict(domain=row['domain'],qid=row['qid'],retained=retained,offers=offers) | choices(query,retained,texts,signals)


def freeze_native(args):
    lock_path = args.archive_dir/'retained_evidence_pair_lock_20261211.json'
    lock = load_json(lock_path)
    if lock['smoke']:
        raise ValueError('The test needs the full two reserves')
    prior = {key(r):r for r in prepare(args.archive_dir)}
    by_domain = defaultdict(list)
    for row in lock['rows']:
        by_domain[row['domain']].append(row)
    source_hashes = {'context_pair_lock':file_sha(lock_path)}
    outputs = defaultdict(list)
    for domain, rows in sorted(by_domain.items()):
        folder = args.data_root/domain
        docs, topics = folder/'documents.jsonl',folder/'examples_train.jsonl'
        hashes = {p.name:file_sha(p) for p in (docs,topics)}
        if hashes!=lock['sources'][domain]:
            raise ValueError(f'Corpus or topics differ from the paired text trial in {domain}')
        wanted = {doc for row in rows for doc in row['current']}
        texts = read_text(docs,wanted)
        ids = {r['qid'] for r in rows}
        with topics.open(encoding='utf-8') as handle:
            questions = {r['id']:query_limit(strip_html(r['query']))
                         for r in (json.loads(line) for line in handle if line.strip()) if r['id'] in ids}
        for row in rows:
            evidence = prior[key(row)]
            if evidence['current']!=row['current']:
                raise ValueError(f'Existing proof and paired trial start order differ for {key(row)}')
            scores = {doc:grade(obs) for doc,obs in evidence['proof'].items()}
            outputs[row['panel']].append(make_row(row,questions[row['qid']],texts,scores,row['current'],row['offers']))
    if [len(outputs[name]) for name in NATIVE]!=[109,242]:
        raise ValueError('Unexpected native populations')
    for name in ('near-adapter-reserve-20261126','locked-local-vote-reserve-242-20261126','paired-membership-20261127'):
        source_hashes[name]=file_sha(args.archive_dir/f'{name}.tar.gz')
    return dict(outputs),source_hashes


def freeze_external(args):
    packet = load(args.external_queries)
    locked = load_json(args.archive_dir/'probe_bge_confirmation_lock_20261202.json')
    if packet['query_sha256']!=locked['query_sha256']:
        raise ValueError('External query inputs differ from the earlier frozen transfer')
    paragraphs, manifest = packet['rows'], locked['datasets']
    offers_file = args.archive_dir/'reserve_evidence_slots_predictions_20261211.json.gz'
    available = load(offers_file)['panels']
    results, hashes = {}, {'external_queries':file_sha(args.external_queries),'offers':file_sha(offers_file)}
    for dataset in EXTERNAL:
        query = {key(r):r['query'] for r in paragraphs if r['dataset']==dataset}
        corpus = args.external_root/dataset/'data/track1_tempo'/dataset/'documents.jsonl'
        hashes[f'{dataset}_corpus']=file_sha(corpus)
        if hashes[f'{dataset}_corpus']!=manifest[dataset]['fixed_corpus_sha256']:
            raise ValueError(f'External corpus identity differs for {dataset}')
        path = args.archive_dir/f'boundary_replication_{dataset}_rankings_20261203.json.gz'
        rows = load(path)['rows']
        hashes[dataset] = file_sha(path)
        fixed = {key(r):r for r in available[dataset]}
        if query.keys()!=fixed.keys() or query.keys()!={key(row) for row in rows}:
            raise ValueError(f'External populations differ for {dataset}')
        texts = read_text(corpus,{d for row in rows for d in row['ranks']['tuned'][:10]})
        output = []
        for row in rows:
            orders = [row['ranks'][a] for a in ('tuned','zero')]
            ranks = [{doc: i for i,doc in enumerate(order,1)} for order in orders]
            before = orders[0][:10]
            if before!=fixed[key(row)]['current'] or ranks[0].keys()!=ranks[1].keys():
                raise ValueError(f'External top ten or candidate set differs for {key(row)}')
            prior = {doc:sum(1/(60+rank[doc]) for rank in ranks) for doc in before}
            output.append(make_row(row,query_limit(strip_html(query[key(row)])),texts,prior,before,fixed[key(row)]['offers']['mean']))
        results[dataset]=output
    return results,hashes


def summarize(rows, units, native, dataset):
    started = perf_counter()
    recorded, groups, cluster = [], defaultdict(list), []
    stored = Counter()
    for row in rows:
        d,q = key(row)
        support = units.get((d,q),{})
        available = coverage(row['retained'],support)
        if not available:
            continue
        best = max(len(coverage(pair,support)) for pair in combinations(row['retained'],2))
        counts = {arm:len(coverage(pair,support)) for arm,pair in row['pairs'].items()}
        if any(count>best for count in counts.values()):
            raise ValueError(f'Candidate coverage exceeds its label oracle for {d}/{q}')
        unseen = {}
        for arm,pair in row['pairs'].items():
            seen = coverage(pair,support)
            unseen[arm] = sum(bool(out-seen) and not (out-available)
                              for doc in row['offers'] for out in [coverage([doc],support)])
        index = len(recorded)
        groups[d].append(index)
        cluster.append(dict(corpus_sha256=d if native else dataset,
                            positive_ids=(['family:'+q.rsplit('_',1)[0]] if native else [])
                            + [doc for doc in sorted(set().union(*support.values()))]))
        recorded.append(dict(domain=d,qid=q,retained_hits=len(available),best_pair=best,counts=counts,hidden_duplicates=unseen))
        stored.update(counts)
    domains = sorted(groups)
    indices = [np.asarray(groups[d]) for d in domains]
    matrix = np.asarray([[r['counts'][arm]/r['retained_hits'] for arm in ARMS] for r in recorded])
    macro = np.mean([matrix[g].mean(axis=0) for g in indices],axis=0)
    contrasts = [('normalized_clause','grade'),('normalized_clause','first'),('normalized_clause','raw_clause'),
                 ('grade','first'),('term_union','first')]
    changes = np.column_stack([matrix[:,ARMS.index(a)]-matrix[:,ARMS.index(b)] for a,b in contrasts])
    paired = paired_intervals(cluster,indices,changes,domains,[f'{a}_vs_{b}' for a,b in contrasts])
    return dict(queries=len(rows),has_retained_support=len(recorded),
                scored_queries_with_labels=sum(bool(units.get(key(row))) for row in rows),
                retained_hits=sum(r['retained_hits'] for r in recorded),best_pair=sum(r['best_pair'] for r in recorded),
                hit_counts=stored,macro=dict(zip(ARMS,macro.tolist(),strict=True)),paired=paired,
                hidden_duplicates={arm:sum(r['hidden_duplicates'][arm] for r in recorded) for arm in ARMS},
                mean_words={arm:float(np.mean([r['words'][arm] for r in rows])) for arm in ARMS},
                cpu_seconds=perf_counter()-started,rows=recorded)


def evaluate(args):
    frozen = load(args.predictions)
    native = [r for name in NATIVE for r in frozen['panels'][name]]
    files = {d:args.data_root/d/'qrels_steps_train.txt' for d in {r['domain'] for r in native}}
    known = {d:read_steps(path) for d,path in files.items()}
    label_hashes = {f'{d}/qrels_steps_train.txt':file_sha(path) for d,path in files.items()}
    units = {key(r):known[r['domain']].get(r['qid'],{}) for r in native}
    report = {name:summarize(frozen['panels'][name],units,True,name) for name in NATIVE}
    report['reteco_351'] = summarize(native,units,True,'reteco_351')
    pooled = report['reteco_351']
    if (pooled['retained_hits'],pooled['hit_counts']['first'],pooled['best_pair'])!=(484,262,481):
        raise ValueError('Prior exact retained-context coverage does not replay')
    for dataset in EXTERNAL:
        positive, _, hashes = external_labels(args.archive_dir,dataset)
        label_hashes.update(hashes)
        mapped = {q:{doc:{doc} for doc in relevant} for q,relevant in positive.items()}
        report[dataset] = summarize(frozen['panels'][dataset],mapped,False,dataset)
    main = 'normalized_clause_vs_grade'
    advance = (all(report[name]['paired']['estimates'][main]['point']>0 for name in NATIVE)
               and pooled['paired']['estimates'][main]['shared_support_ci95'][0]>0.)
    save(args.output,dict(panels=report,predictions_sha256=file_sha(args.predictions),label_sha256=label_hashes,advance=advance,
                           new_model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))
    for name,group in report.items():
        print(name,group['macro'],group['hit_counts'],group['paired']['estimates'][main]['shared_support_ci95'],flush=True)
    print('Advance:',advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    for name in ('archive-dir','data-root','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    for name in ('external-root','external-queries','predictions'):
        cli.add_argument(f'--{name}',type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage=='freeze':
        if not (args.external_root and args.external_queries):
            cli.error('Freeze requires the canonical independent corpora and frozen queries')
        started = perf_counter()
        native,native_hashes = freeze_native(args)
        external,external_hashes = freeze_external(args)
        save(args.output,dict(panels=native|external,source_sha256=native_hashes|external_hashes,
                               cpu_seconds=perf_counter()-started))
    else:
        if not args.predictions:
            cli.error('Score requires the frozen choices')
        evaluate(args)


if __name__ == '__main__':
    main()
