"""Grade three precomputed corroboration experiments; preserve BEIR graded relevance."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile

import numpy as np
import pytrec_eval

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from evaluate_bright_full_pipeline import components
from evaluate_fixed_pool_cutoff import PUBLIC
from fit_retriever_corroboration import EXTERNAL, FIT, forecast_path
from prepare_scifact_cutoff import DATASETS
from score_query_fusion_ce import digest


def judgments(dataset, rows, root):
    if dataset == 'native':
        binary = label_bank(rows, root/'data/track1_tempo', None, 'reteco')
        return {key:{doc:1 for doc in values} for key, values in binary.items()}
    directory = EXTERNAL if dataset == 'nfcorpus' else 'second-retriever-scifact-20261203'
    archive = root/'experiments'/directory/f'{dataset}.zip'
    assert file_sha(archive) == DATASETS[dataset][0]
    gold = defaultdict(dict)
    with zipfile.ZipFile(archive) as z, z.open(f'{dataset}/qrels/test.tsv') as labels:
        assert next(labels).strip() == b'query-id\tcorpus-id\tscore'
        for line in labels:
            q, doc, score = line.decode().split()
            gold[dataset,q][doc] = int(score)
    return gold


def evaluate(dataset, packet, root):
    rows = packet['rows']
    gold = judgments(dataset, rows, root)
    domains = DOMAINS if dataset == 'native' else (dataset,)
    groups = [np.array([i for i,r in enumerate(rows) if r['domain'] == d]) for d in domains]
    arms = tuple(rows[0]['ranks'])
    measures = ['vs_rrf','vs_nonzero_mean','vs_permuted','mean_vs_rrf']
    metric = np.zeros((len(rows), len(arms)))
    gain = np.zeros((len(rows), len(measures)))
    per_domain, out = {}, []
    discounts = 1 / np.log2(np.arange(10)+2)
    maximum_error = 0.
    for d, group in zip(domains, groups, strict=True):
        qrels = {rows[i]['qid']:gold[d,rows[i]['qid']] for i in group}
        scorer = pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut.10'})
        for j, arm in enumerate(arms):
            runs = {rows[i]['qid']:{doc:float(100-k) for k, doc in enumerate(rows[i]['ranks'][arm])} for i in group}
            scores = scorer.evaluate(runs)
            assert scores.keys() == runs.keys()
            for i in group:
                q = rows[i]['qid']
                labels = qrels[q]
                ideal = sorted([x for x in labels.values() if x>0],reverse=True)[:10]
                assert ideal
                dcg = sum(labels.get(doc,0)*discount for doc,discount in zip(rows[i]['ranks'][arm][:10],discounts,strict=True))
                value = dcg / (discounts[:len(ideal)] @ ideal)
                metric[i,j] = scores[q]['ndcg_cut_10']
                maximum_error = max(maximum_error,abs(value-metric[i,j]))
        per_domain[d] = dict(zip(arms,metric[group].mean(0).tolist(),strict=True))
    assert maximum_error < 1e-12
    for i,row in enumerate(rows):
        values = dict(zip(arms,metric[i],strict=True))
        gain[i] = [values['calibrated']-values['rrf'],values['calibrated']-values['nonzero_mean'],
                   values['calibrated']-values['permuted'],values['nonzero_mean']-values['rrf']]
        relevant = {doc for doc,rel in gold[row['domain'],row['qid']].items() if rel>0}
        baseline = set(row['ranks']['rrf'][:10]) & relevant
        second = set(row['second_only'])
        counts = {}
        for arm in arms:
            head = set(row['ranks'][arm][:10]) & relevant
            counts[arm] = dict(second_only_positive=len(second & head), retained=len(head & baseline),
                               added=len(head-baseline), lost=len(baseline-head))
        out.append(dict(domain=row['domain'],qid=row['qid'],positive_ids=sorted(relevant),corpus_sha256=row['domain'],
                        metrics=values,head_counts=counts))
    cluster = [r['component'] for r in rows] if dataset == 'native' else components(out).tolist()
    inference = paired_intervals(out,groups,gain,list(domains),measures,cluster)
    sizes = Counter(cluster)
    totals = {arm:{k:sum(r['head_counts'][arm][k] for r in out) for k in out[0]['head_counts'][arm]} for arm in arms}
    return dict(rows=[{k:v for k,v in r.items() if k not in ('corpus_sha256','positive_ids')} for r in out],
                macro=dict(zip(arms,np.mean([metric[g].mean(0) for g in groups],axis=0).tolist(),strict=True)),
                per_domain=per_domain,head_count_totals=totals, paired=inference,
                largest_shared_component=max(sizes.values()),shared_component_count=len(sizes),
                max_abs_independent_metric_error=maximum_error,prediction_sha256=packet['sha256'])


def main(root):
    fit = json.loads(FIT.read_text(encoding='utf8'))
    packets = {d:load(forecast_path(d)) for d in ('native','scifact','nfcorpus')}
    for d,n in [('native',767),('scifact',300),('nfcorpus',323)]:
        p = packets[d]
        assert len(p['rows']) == n and digest(p['rows']) == p['sha256'] and fit['model_sha256'] == p['fit_sha256']
    reports = {d:evaluate(d,p,root) for d,p in packets.items()}
    criteria = []
    for d,ci in [('native','shared_support_ci95'),('nfcorpus','paired_query_ci95')]:
        estimates = reports[d]['paired']['estimates']
        criteria.append((min(estimates[k]['point'] for k in ('vs_rrf','vs_nonzero_mean'))>0,
                         estimates['vs_rrf']['point']>=.01 and estimates['vs_rrf'][ci][0]>0))
    advance = all(a for a,b in criteria) and any(b for a,b in criteria)
    save(PUBLIC/'retriever_corroboration_results_20261203.json.gz',dict(datasets=reports,advance=advance))
    print({d:r['macro'] for d,r in reports.items()},'advance',advance)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(cli.parse_args().root)
