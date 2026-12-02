"""Measure passage preferences under real, disjoint reference questions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from check_head_release import fingerprint
from conditional_residual_retrieval import file_sha, load, save
from score_query_fusion_ce import digest


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def prepare(root, public, work, lock):
    source = root / 'data/external_evidence_20261129/musique-dev.jsonl'
    assert file_sha(source) == lock['source_file_sha256']
    original = load(root / 'experiments/musique-reciprocal-20261203/scoring-inputs.private.json.gz')
    assert digest(original['rows']) == lock['input_sha256']
    forbidden_ids = {r['qid'] for r in original['rows']}
    forbidden_text = {normalize(r['query']) for r in original['rows']}
    documents = sorted({doc for r in original['rows'] for doc in r['docs']})
    requested = set(documents)
    eligible = defaultdict(list)
    for line in source.read_text(encoding='utf8').splitlines():
        example = json.loads(line)
        qid, query = example['id'], example['question']
        if qid in forbidden_ids or normalize(query) in forbidden_text:
            continue
        paragraphs = {'wiki-' + fingerprint([p['title'], p['paragraph_text']])[:24] for p in example['paragraphs']}
        if requested.isdisjoint(paragraphs):
            priority = hashlib.sha256(('musique-reference-20261203/' + qid).encode()).hexdigest()
            eligible[int(qid[0])].append((priority, qid, query))
    rows = []
    refs = []
    used = set(forbidden_text)
    for hop in (2, 3, 4):
        selected = 0
        for _, qid, query in sorted(eligible[hop]):
            normalized = normalize(query)
            if normalized in used:
                continue
            used.add(normalized)
            refs.append(dict(qid=qid, hop=hop, half=selected % 2))
            rows.append(dict(dataset='musique', domain='reference', qid=qid, query=query, docs=documents))
            selected += 1
            if selected == 4:
                break
        assert selected == 4
    assert len(documents) == 64
    work.mkdir(parents=True, exist_ok=True)
    queries = [{k:r[k] for k in ('dataset','domain','qid','query')} for r in rows]
    packet = dict(rows=rows, input_sha256=digest(rows), query_sha256=digest(queries))
    save(work / 'inputs.private.json.gz', packet)
    manifest = dict(references=refs, documents=documents, input_sha256=packet['input_sha256'],
                    query_sha256=packet['query_sha256'], eligible_before_text_dedup={h:len(v) for h,v in eligible.items()},
                    crossed_cases_sha256=lock['cases_sha256'], source_file_sha256=lock['source_file_sha256'])
    (public / 'musique_reference_lock_20261203.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')


def grade(public, lock):
    spec = json.loads((public / 'musique_reference_lock_20261203.json').read_text())
    assert digest(lock['cases']) == spec['crossed_cases_sha256'] == lock['cases_sha256']
    docs = spec['documents']
    indices = {doc:i for i,doc in enumerate(docs)}
    cases = lock['cases']
    pairs, inv, group_nodes = {}, [], defaultdict(set)
    for q,t,d,e in cases:
        index = pairs.setdefault((q,t), len(pairs))
        inv.append(index)
        group_nodes[index].update([('q',q),('q',t),('d',d),('d',e)])
    inv = np.asarray(inv)
    nodes, irow, icol = {}, [], []
    for i, identity in group_nodes.items():
        for entry in sorted(identity):
            irow.append(i)
            icol.append(nodes.setdefault(entry,len(nodes)))
    m = coo_matrix((np.ones(len(irow)), (irow,icol)), shape=(len(pairs),len(nodes))).tocsr()
    groups, labels = connected_components(m @ m.T, directed=False)
    assert groups == 21 and len(pairs) == 115
    counts = np.bincount(inv)
    sizes = np.bincount(labels)
    draws = np.random.default_rng(20261203).integers(groups, size=(10000,groups))
    random = np.random.default_rng(20261204)
    permutations = [random.permutation(len(docs)) for _ in range(2000)]
    def summary(delta):
        sums = np.bincount(labels,weights=delta)
        samples = sums[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        leave = [delta[labels!=i].mean() for i in range(groups)]
        return dict(mean=float(delta.mean()), ci95=np.quantile(samples,[.025,.975]).tolist(),
                    leave_one_range=[float(min(leave)),float(max(leave))])
    effects, by_arm, report = {}, {}, {}
    d_idx = np.array([indices[row[2]] for row in cases])
    e_idx = np.array([indices[row[3]] for row in cases])
    for arm in ('zero','tuned'):
        reference = load(public / f'musique_reference_{arm}_scores_20261203.json.gz')
        original = load(public / f'musique_reciprocal_{arm}_scores_20261203.json.gz')
        for b, plan in ((reference,spec),(original,lock)):
            assert b['input_sha256']==plan['input_sha256'] and b['query_sha256']==plan['query_sha256']
            assert b['model_sha256']==lock['expected_model_sha256'][arm] and b['row_sha256']==digest(b['rows'])
            assert b['new_cost']['inference_dtype']=='float32' and b['new_cost']['gpu'] is None
        bank = {r['qid']:r for r in reference['rows']}
        refs = spec['references']
        assert len(bank)==len(reference['rows'])==len(refs)==12
        batches = []
        for ref in refs:
            row = bank[ref['qid']]
            assert row['docs']==docs and len(row['documents'])==len(docs)
            batches.append([entry['score'] for entry in row['documents']])
        scores = np.asarray(batches)
        halves = np.asarray([r['half'] for r in refs])
        prior = scores.mean(axis=0)
        orig = {(r['qid'],d):entry['score'] for r in original['rows'] for d,entry in zip(r['docs'],r['documents'],strict=True)}
        first = np.array([orig[q,d]-orig[q,e] for q,t,d,e in cases])
        second = np.array([orig[t,e]-orig[t,d] for q,t,d,e in cases])
        base = (first>0) & (second>0)
        def corrected(offset):
            shift = offset[d_idx]-offset[e_idx]
            a,b = first-shift,second+shift
            assert np.allclose(a+b,first+second,rtol=0,atol=1e-12)
            return (a>0) & (b>0)
        def by_pair(raw):
            return np.bincount(inv, weights=raw) / counts
        chosen = corrected(prior)
        original_score = by_pair(base)
        delta = by_pair(chosen)-original_score
        shuffled = np.array([(by_pair(corrected(prior[p]))-original_score).mean() for p in permutations])
        center = delta.mean()
        effects[arm] = delta
        by_arm[arm] = dict(baseline=original_score.mean(), corrected=by_pair(chosen).mean(),
            paired_effect=summary(delta), gained_raw=int((chosen & ~base).sum()), lost_raw=int((base & ~chosen).sum()),
            sham_quantiles=np.quantile(shuffled,[.025,.5,.975]).tolist(),
            matched_sham_midrank=float((np.sum(shuffled<center)+.5*np.sum(shuffled==center))/len(shuffled)),
            reference_half_spearman=float(spearmanr(scores[halves==0].mean(axis=0),scores[halves==1].mean(axis=0)).statistic),
            cost=reference['new_cost'], source_bank_sha256=reference['row_sha256'])
        report[arm]=dict(priors=dict(zip(docs,prior.tolist(),strict=True)), raw_before=base.tolist(),raw_after=chosen.tolist())
    result=dict(arms=by_arm,adapted_minus_original_correction=summary(effects['tuned']-effects['zero']),
                shared_component_sizes=sorted(sizes.tolist(),reverse=True), cases_sha256=lock['cases_sha256'], details=report)
    save(public/'musique_reference_results_20261203.json.gz',result)
    print(json.dumps(by_arm,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','grade'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=cli.parse_args()
    lock=json.loads((args.public/'musique_reciprocal_support_lock_20261203.json').read_text())
    if args.stage=='prepare':
        prepare(args.root,args.public,args.root/'experiments/musique-reference-20261203',lock)
    else:
        grade(args.public,lock)
