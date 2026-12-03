"""Decompose fixed-checkpoint retrieval changes into query, document and interaction terms."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from check_head_release import label_bank
from conditional_residual_retrieval import DOMAINS as NATIVE, load, save
from evaluate_bright_full_pipeline import components
from ir_metrics import ndcg_at_k
from prepare_bright_full_pipeline import DOMAINS as BRIGHT
from score_query_fusion_ce import digest
from search_dense_residual_switches import CELLS,INTERACTION_CELLS,PUBLIC,output


def overlapping_candidates(rank_rows):
    groups=defaultdict(list)
    for r in rank_rows:
        groups[r['domain'],r['fold']].append(r)
    sums,pairs=defaultdict(Counter),Counter()
    for (domain,_),rows in groups.items():
        n=len(rows)
        pairs[domain]+=n*(n-1)
        for cell in CELLS:
            freq=Counter(d for r in rows for d in r['ranks'][cell])
            sums[domain][cell]+=sum(f*(f-1) for f in freq.values())
    per_domain={d:{c:v[c]/pairs[d] for c in CELLS} for d,v in sums.items() if pairs[d]}
    return dict(per_domain=per_domain,ordered_query_pair_counts=pairs,
                macro={c:float(np.mean([v[c] for v in per_domain.values()])) for c in CELLS})


def summarize(rows, domains, groups):
    cells={c:np.array([r['cells'][c] for r in rows]) for c in CELLS}
    original, query, document, both = (cells[c] for c in CELLS)
    metrics=('ndcg10','recall100')
    values={
        'query_contribution':((query-original)+(both-document))/2,
        'document_contribution':((document-original)+(both-query))/2,
        'interaction':both-query-document+original,
        'total':both-original,
    }
    np.testing.assert_allclose(values['query_contribution']+values['document_contribution'],
                               values['total'],atol=1e-14,rtol=0)
    parts=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    names=[tag+'/'+m for tag in values for m in metrics]
    diff=np.column_stack(list(values.values()))
    effects=paired_intervals(rows,parts,diff,domains,names,groups)
    per={d:{c:dict(zip(metrics,cells[c][g].mean(0).tolist())) for c in CELLS} for d,g in zip(domains,parts)}
    macro={c:dict(zip(metrics,np.mean([cells[c][g].mean(0) for g in parts],0).tolist())) for c in CELLS}
    return dict(queries=len(rows),macro=macro,per_domain=per,effects=effects)


def interaction_report(rows,domains,groups):
    metrics=('ndcg10','recall100')
    p=[np.array([i for i,r in enumerate(rows) if r['domain']==d]) for d in domains]
    vals={c:np.array([r['cells'][c] for r in rows]) for c in INTERACTION_CELLS}
    contrasts=[('additive_full','11'),('additive_full','00'),('additive_full','01'),('additive_half','joint_half')]
    names=[f'{a}_minus_{b}/{m}' for a,b in contrasts for m in metrics]
    diffs=np.column_stack([vals[a]-vals[b] for a,b in contrasts])
    per={d:{c:dict(zip(metrics,x[g].mean(0).tolist())) for c,x in vals.items()} for d,g in zip(domains,p)}
    macro={c:dict(zip(metrics,np.mean([x[g].mean(0) for g in p],0).tolist())) for c,x in vals.items()}
    return dict(queries=len(rows),macro=macro,per_domain=per,effects=paired_intervals(rows,p,diffs,domains,names,groups))


def grade(root,interaction=False):
    cells=INTERACTION_CELLS if interaction else CELLS
    analyze=interaction_report if interaction else summarize
    packets={}
    for dataset in ('native','bright'):
        p=load(output(dataset,interaction))
        assert p['dataset']==dataset and p['sha256']==digest(p['rows'])
        packets[dataset]=p
    assert packets['native']['model_hashes']==packets['bright']['model_hashes']
    for dataset,p in packets.items():
        native=dataset=='native'
        if native:
            refs=label_bank(p['rows'],root/'data/track1_tempo',None,'reteco')
            split=json.loads((PUBLIC/'native_crossfit_assignment_20261203.json').read_text(encoding='utf8'))
            assert digest(split['rows'])==split['sha256']
            metadata={(r['domain'],r['qid']):r for r in split['rows']}
        else:
            previous=load(root/'experiments/bright-full-pipeline-20261202/graded-query-metrics.private.json.gz')
            assert digest(previous['rows'])==previous['sha256']
            metadata={(r['domain'],r['qid']):r for r in previous['rows']}
            refs={k:set(v['positive_ids']) for k,v in metadata.items()}
        by_question=defaultdict(dict)
        for r in p['rows']:
            key=r['domain'],r['qid']
            gold=refs[key]
            assert gold and set(r['ranks'])==set(cells) and r['fold'] not in by_question[key]
            if native:
                assert r['fold']==metadata[key]['fold']
            measures={}
            for c,rank in r['ranks'].items():
                assert len(set(rank))==len(rank)==100
                measures[c]=[ndcg_at_k(rank,gold),len(set(rank)&gold)/len(gold)]
            by_question[key][r['fold']]=measures
        rows=[]
        for (d,q),fits in by_question.items():
            assert len(fits)==(1 if native else 3)
            ref=metadata[d,q]
            item=dict(domain=d,qid=q,by_fit=fits,cells={c:np.mean([v[c] for v in fits.values()],0).tolist() for c in cells})
            if native:
                item['component']=ref['component']
            else:
                item.update(positive_ids=ref['positive_ids'],corpus_sha256=ref['corpus_sha256'],
                            flagged=ref['native_exact_overlap'] or ref['lexical_source_overlap'])
            rows.append(item)
        assert len(rows)==(1211 if native else 1384)
        names=NATIVE if native else BRIGHT
        reports={'all':analyze(rows,names,[r['component'] for r in rows] if native else components(rows))}
        by_fit={}
        for f in range(3):
            sample=[r for r in rows if f in r['by_fit']]
            domains=sorted({r['domain'] for r in sample})
            by_fit[f]=dict(queries=len(sample),domains=domains,macro={c:np.mean([
                np.mean([r['by_fit'][f][c] for r in sample if r['domain']==d],0) for d in domains],0).tolist() for c in cells})
        if not native:
            clean=[r for r in rows if not r['flagged']]
            assert len(clean)==1377
            reports['overlap_removed']=analyze(clean,names,components(clean))
        result=dict(dataset=dataset,reports=reports,by_fit=by_fit,prediction_sha256=p['sha256'],
                    mean_shared_candidates=overlapping_candidates(p['rows']),
                    rows=[{k:v for k,v in r.items() if k not in ('positive_ids','corpus_sha256')} for r in rows])
        stage='interaction_effects' if interaction else 'switch_effects'
        save(PUBLIC/f'{dataset}_dense_{stage}_20261203.json.gz',result)
        print(dataset,reports['all']['macro'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--score-interaction',action='store_true')
    args=cli.parse_args();grade(args.root,args.score_interaction)
