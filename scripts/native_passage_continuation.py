"""Find exact boundary continuations using only corpus text and frozen native rankings."""
import argparse
from collections import defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
from time import perf_counter, process_time
import unicodedata

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_rejected_swap_evidence import read_documents
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from coverage_cf_bound import ndcg10, read_qrels
from lib_reteco import read_trec_run
from score_query_fusion_ce import digest


def words(text):
    return re.findall(r'\w+',unicodedata.normalize('NFKC',html.unescape(text)).casefold())


def boundary_matches(corpus, seeds):
    originals={k:words(v) for k,v in read_documents(corpus,seeds).items()}
    prefix,suffix=defaultdict(list),defaultdict(list)
    for doc,ws in originals.items():
        for k in range(24,min(128,len(ws)-12)+1):
            prefix[tuple(ws[len(ws)-k:len(ws)-k+8])].append((doc,k))
            suffix[tuple(ws[k-8:k])].append((doc,k))
    edges=defaultdict(dict)
    oversized=set()
    documents=0
    with corpus.open(encoding='utf8') as f:
        for line in f:
            record=json.loads(line)
            ident=record['id']
            ws=words(record['content'])
            documents+=1
            if len(ws)<36:
                continue
            blocks=(('next',prefix.get(tuple(ws[:8]),())),('previous',suffix.get(tuple(ws[-8:]),())))
            for direction,candidates in blocks:
                for seed,k in candidates:
                    key=(seed,direction)
                    if key in oversized or seed==ident or len(ws)<k+12:
                        continue
                    other=originals[seed]
                    correct=other[-k:]==ws[:k] if direction=='next' else ws[-k:]==other[:k]
                    if correct:
                        group=edges[key]
                        group[ident]=max(k,group.get(ident,0))
                        if len(group)>8:
                            oversized.add(key)
                            del edges[key]
    return edges,dict(documents_scanned=documents,unique_seeds=len(seeds),ambiguous_directions=len(oversized),
                      usable_directions=len(edges),retained_edges=sum(map(len,edges.values())))


def freeze(repo,root):
    public=repo/'results/analysis'
    inputs=defaultdict(list)
    folds=[]
    for fold in range(3):
        path=public/f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
        bank=load(path)
        assert digest(bank['rows'])==bank['sha256']
        for r in bank['rows']:
            inputs[r['domain']].append((r['qid'],r['ranks']['tuned/fusion']))
        folds.append(file_sha(path))
    summary={}
    rows=[]
    began,cpu=perf_counter(),process_time()
    for domain in DOMAINS:
        start=perf_counter()
        corpus=root/f'data/track1_tempo/{domain}/documents.jsonl'
        run=root/f'runs/dense_mxbai_{domain}_train.trec'
        dense=read_trec_run(run)
        edges,metrics=boundary_matches(corpus,{d for _,rank in inputs[domain] for d in rank[:10]})
        for q,base in inputs[domain]:
            assert len(base)==len(set(base))==100 and set(base)=={d for _,_,d in dense[q][:100]}
            original=set(base)
            entrants={}
            for h,seed in enumerate(base[:10]):
                for direction in ('previous','next'):
                    for d,k in edges.get((seed,direction),{}).items():
                        if d in original:
                            continue
                        support=(h,-k,direction)
                        if d not in entrants or support<entrants[d]:
                            entrants[d]=support
            ordered=sorted(entrants,key=lambda d:(*entrants[d][:2],hashlib.sha256(f'continuation|{q}|{d}'.encode()).digest()))
            add=ordered[:10]
            control=[d for _,_,d in dense[q][100:100+len(add)]]
            assert len(add)==len(control) and not original.intersection(control)
            rows.append(dict(domain=domain,qid=q,base=base,continuations=add,deeper_dense=control,
                             evidence=[dict(seed=base[entrants[d][0]],length=-entrants[d][1],direction=entrants[d][2]) for d in add]))
        summary[domain]=metrics|dict(corpus_sha256=file_sha(corpus),dense_run_sha256=file_sha(run),seconds=perf_counter()-start)
        print(domain,summary[domain]['retained_edges'],flush=True)
    assert len(rows)==1211
    save(public/'native_passage_continuation_candidates_20261203.json.gz',dict(rows=rows,sha256=digest(rows),folds=folds,
             domains=summary,wall_seconds=perf_counter()-began,cpu_seconds=process_time()-cpu,model_calls=0,prompt_tokens=0))


def grade(repo,root):
    public=repo/'results/analysis'
    packet=load(public/'native_passage_continuation_candidates_20261203.json.gz')
    assert digest(packet['rows'])==packet['sha256'] and len(packet['rows'])==1211
    original=load(public/'native_crossfit_results_20261203.json.gz')
    native={(r['domain'],r['qid']):r for r in original['per_query']}
    assert set(native)=={(r['domain'],r['qid']) for r in packet['rows']}
    inventory=load(public/'native_minimum_evidence_inventory_20261203.json.gz')
    steps={(r['domain'],r['qid']):[set(x) for x in r['steps']] for r in inventory['rows']}
    labels={d:read_qrels(root/f'data/track1_tempo/{d}/qrels_train.txt') for d in DOMAINS}
    rows=[]
    for r in packet['rows']:
        d,q=r['domain'],r['qid']
        gold=labels[d][q]
        annotated=steps.get((d,q),[])
        scores={}
        for arm in ('base','continuations','deeper_dense'):
            pool=r['base'] if arm=='base' else r['base'][:100-len(r[arm])]+r[arm]
            assert len(pool)==len(set(pool))==100
            positives=gold.intersection(pool)
            scores[arm]=dict(recall=len(positives)/len(gold),oracle=ndcg10(sorted(positives),gold),
                             steps_available=int(all(t&set(pool) for t in annotated)) if annotated else None)
        assert abs(scores['base']['recall']-native[d,q]['recall100'])<1e-12
        rows.append(dict(domain=d,qid=q,component=native[d,q]['component'],slots=len(r['continuations']),scores=scores))
    reports={}
    for metric in ('recall','oracle','steps_available'):
        subset=[r for r in rows if r['scores']['base'][metric] is not None]
        groups=[np.array([i for i,r in enumerate(subset) if r['domain']==d]) for d in DOMAINS]
        assert all(len(g) for g in groups)
        vals=np.asarray([[r['scores'][a][metric] for a in ('base','continuations','deeper_dense')] for r in subset])
        effects=np.column_stack((vals[:,1]-vals[:,0],vals[:,1]-vals[:,2]))
        reports[metric]=dict(queries=len(subset),means=dict(zip(('base','continuations','deeper_dense'),
            np.mean([vals[g].mean(0) for g in groups],axis=0).tolist(),strict=True)),inference=paired_intervals(
            subset,groups,effects,DOMAINS,('vs_original','vs_matched_control'),[r['component'] for r in subset]))
    eff=reports['recall']['inference']['estimates']
    passed=bool(eff['vs_original']['point']>=.005 and eff['vs_original']['paired_query_ci95'][0]>0
                and eff['vs_matched_control']['point']>0)
    save(public/'native_passage_continuation_results_20261203.json.gz',dict(reports=reports,rows=rows,advance=passed,
         changed_queries=sum(r['slots']>0 for r in rows),total_slots=sum(r['slots'] for r in rows),rank_sha256=packet['sha256']))
    print('Candidate recall',reports['recall']['means'],'Advance',passed)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','grade'))
    cli.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    a=cli.parse_args()
    (freeze if a.stage=='freeze' else grade)(a.repo,a.root)
