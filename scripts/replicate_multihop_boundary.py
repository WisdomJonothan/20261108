"""Freeze and evaluate matched CE checkpoints on the locked multi-hop panels."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from analyze_bright_boundary_transfer import attribute, paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from evaluate_bright_full_pipeline import ndcg
from score_query_fusion_ce import digest


DATASETS = ('musique','multihop_news')
MEASURES = ('ndcg10_delta','dense_top10','dense_11_to_100','outside_minus_inside','recall10_delta','all_support10_delta')


def freeze(dataset, work, public, lock):
    original = work.parent/'probe-bge-confirmation-20261202'/dataset
    source = lock['datasets'][dataset]
    relpath = public/f'probe_bge_confirmation_{dataset}_retrieval_20261202.json.gz'
    tunedpath = public/f'probe_bge_confirmation_{dataset}_rankings_20261202.json.gz'
    assert file_sha(relpath) == source['retrieval_file_sha256']
    assert file_sha(tunedpath) == source['tuned_rank_file_sha256']
    retrieval, archived = load(relpath), load(tunedpath)
    banks = [load(work/dataset/'zero.private.json.gz'),load(original/'ce.private.json.gz')]
    zero, tuned = banks
    assert zero['recipe'] == tuned['recipe']
    assert [c['model_sha256'] for c in banks] == [lock['zero_ce_sha256'],lock['tuned_ce_sha256']]
    assert zero['input_sha256'] == tuned['input_sha256'] == source['inputs_sha256']
    assert zero['query_sha256'] == tuned['query_sha256']
    assert all(digest(c['rows']) == c['row_sha256'] for c in banks)
    assert tuned['row_sha256'] == archived['ce_sha256'] == source['tuned_scores_sha256']
    assert digest(retrieval['rows']) == retrieval['sha256'] == archived['retrieval_sha256']
    assert digest(archived['rows']) == archived['sha256']
    rows = []
    for r, a, b, ref in zip(retrieval['rows'],zero['rows'],tuned['rows'],archived['rows'],strict=True):
        assert r['qid'] == a['qid'] == b['qid'] == ref['qid']
        assert r['domain'] == a['domain'] == b['domain'] == ref['domain']
        assert r['docs'] == a['docs'] == b['docs']
        assert all(x['window_input_lengths'] == y['window_input_lengths']
                   for x,y in zip(a['documents'],b['documents'],strict=True))
        pool = r['pools']['original']
        assert len(pool) == len(set(pool)) == 100
        indices = {doc:i for i,doc in enumerate(r['docs'])}
        selected = [indices[d] for d in pool]
        def normalized(scores):
            v = np.asarray(scores, dtype=float)[selected]
            return (v-v.mean())/v.std() if v.std()>1e-12 else v*0
        dense = normalized(r['dense'])
        ranks = {}
        for arm, bank in [('zero',a),('tuned',b)]:
            fused = dense + normalized([x['score'] for x in bank['documents']])
            ranks[arm] = [pool[i] for i in np.argsort(-fused,kind='stable')]
        assert ranks['tuned'] == ref['ranks']['original/local']
        rows.append(dict(domain=r['domain'],qid=r['qid'],dense=pool,ranks=ranks,
            original_pool_cost={k:sum(a['documents'][i][k] for i in selected) for k in ('model_inputs','input_tokens')}))
    assert len(rows) == source['questions']
    phase = json.loads((work/dataset/'zero-process.json').read_text(encoding='utf-8-sig'))
    assert phase['exit_code'] == 0
    path = public/f'boundary_replication_{dataset}_rankings_20261203.json.gz'
    packet = dict(rows=rows,sha256=digest(rows),input_sha256=source['inputs_sha256'],
        zero_scores_sha256=zero['row_sha256'],tuned_scores_sha256=tuned['row_sha256'],
        matched_tuned_ranks=len(rows),zero_process=phase,zero_union_cost=zero['new_cost'],
        scope='Both complete rank orders on the original 100 candidates; no labels read by this stage.')
    if path.exists():
        assert load(path) == packet
    else:
        save(path,packet)
    dest = public/f'boundary_replication_{dataset}_zero_scores_20261203.json.gz'
    if dest.exists():
        assert file_sha(dest) == file_sha(work/dataset/'zero.private.json.gz')
    else:
        shutil.copyfile(work/dataset/'zero.private.json.gz',dest)
    print(dataset,'complete matched predictions',len(rows),flush=True)


def evaluate(root, public, lock):
    from check_head_release import label_bank
    packets = {}
    for dataset in DATASETS:
        p = public/f'boundary_replication_{dataset}_rankings_20261203.json.gz'
        packet = load(p)
        assert digest(packet['rows']) == packet['sha256']
        assert packet['input_sha256'] == lock['datasets'][dataset]['inputs_sha256']
        assert packet['matched_tuned_ranks'] == len(packet['rows']) == lock['datasets'][dataset]['questions']
        packets[dataset] = packet
    result = {}
    original = json.loads((public/'probe_bge_confirmation_lock_20261202.json').read_text())
    original_report = json.loads((public/'probe_bge_confirmation_summary_20261202.json').read_text())
    for dataset, packet in packets.items():
        source = root/'data/external_evidence_20261129'
        names = {'musique':'musique-dev.jsonl','multihop_news':'news-queries.json'}
        assert file_sha(source/names[dataset]) == original['datasets'][dataset]['source_sha256']
        rows = packet['rows']
        gold = label_bank(rows,None,source,dataset)
        values, clusters, scores = [], [], []
        for r in rows:
            g = gold[r['domain'],r['qid']]
            zero,tuned = (r['ranks'][k] for k in ('zero','tuned'))
            attribution = attribute(r['dense'],zero,tuned,g)
            inside,outside = np.array(attribution['change']).sum(axis=1)
            z,t = set(zero[:10]),set(tuned[:10])
            before = [ndcg(zero,g), len(z & g)/len(g), int(g<=z)]
            after = [ndcg(tuned,g), len(t & g)/len(g), int(g<=t)]
            scores.append([before,after])
            values.append([attribution['delta'],inside,outside,outside-inside,after[1]-before[1],after[2]-before[2]])
            clusters.append(dict(positive_ids=list(g),corpus_sha256=lock['datasets'][dataset]['corpus_sha256']))
        strata = sorted({r['domain'] for r in rows})
        groups = [np.array([i for i,r in enumerate(rows) if r['domain']==s]) for s in strata]
        means = np.mean([np.asarray(scores)[g].mean(axis=0) for g in groups], axis=0)
        inference = paired_intervals(clusters,groups,np.asarray(values),strata,MEASURES)
        by_arm = {arm:dict(zip(('ndcg10','recall10','all_support10'), vals.tolist(),strict=True))
                  for arm,vals in zip(('zero','tuned'),means,strict=True)}
        assert abs(by_arm['tuned']['ndcg10']-original_report['datasets'][dataset]['metrics']['original/local/ndcg']['point'])<1e-10
        counts = {k:sum(r['original_pool_cost'][k] for r in rows)/len(rows) for k in ('model_inputs','input_tokens')}
        cost = packet['zero_union_cost']
        result[dataset] = dict(questions=len(rows),strata={s:len(g) for s,g in zip(strata,groups,strict=True)},
            predictions_sha256=packet['sha256'],metrics=by_arm,paired_inference=inference,
            logical_original_pool_ce_per_question=counts,zero_research_union_cost=cost,zero_scorer_process=packet['zero_process'],
            zero_research_scoring_seconds_per_question=cost['scoring_seconds']/len(rows),
            zero_research_gpu_stage_hours_per_thousand=cost['scoring_seconds']/len(rows)/3.6,
            zero_research_windows_per_second=cost['model_inputs']/cost['scoring_seconds'],
            new_query_encoding_inputs=0, generated_prompt_tokens=0, generated_tokens=0, paid_api_requests=0)
    passed = all(d['paired_inference']['estimates']['dense_11_to_100']['point']>0 for d in result.values())
    save(public/'boundary_multihop_replication_results_20261203.json.gz',
         dict(datasets=result,positive_deeper_evidence_on_both_panels=passed,scope='Two previously graded external panels, no selection'))
    print('Deeper-evidence point replication',passed,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args = cli.parse_args()
    lock = json.loads((args.public/'boundary_multihop_replication_lock_20261203.json').read_text())
    # The original lock fingerprints a Windows checkout. Git stores this JSON
    # with LF. Verify the same byte identity independent of checkout line endings.
    original_lock = args.public/'probe_bge_confirmation_lock_20261202.json'
    windows_bytes = original_lock.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    assert lock['source_lock_sha256'] in (file_sha(original_lock),hashlib.sha256(windows_bytes).hexdigest())
    if args.stage=='freeze':
        for ds in DATASETS:
            freeze(ds,args.root/'experiments/boundary-multihop-replication-20261203',args.public,lock)
    else:
        evaluate(args.root,args.public,lock)
