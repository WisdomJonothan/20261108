"""Score the frozen relevance-only nomination with the identical native exchange policy."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

from audit_candidate_evidence_flow import read
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from check_head_release import label_bank
from eval_fifth_ranker import query_text
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence
from test_deep_nominations import choose,inference,save
from test_support_anchors import bootstrap


def build(root,work):
    start=perf_counter()
    branch=work/'ordinary'
    branch.mkdir(exist_ok=True)
    predictions=read(work/'conditional-frozen.json.gz')
    assert predictions['sha256']==digest(predictions['rows'])
    choices={(r['domain'],r['qid']):r['arms'] for r in predictions['rows']}
    todo=defaultdict(list)
    for r in read(work/'inputs.private.json.gz')['rows']:
        key=r['domain'],r['qid']
        if key in choices:
            target=choices[key]
            assert target['shallow']==r['arms']['shallow']
            extra=[d for d in target['relevance'] if d not in r['docs']]
            if extra:
                todo[r['domain']].append(dict(domain=r['domain'],qid=r['qid'],docs=extra))
    subset=[]
    for domain,rows in sorted(todo.items()):
        folder=root/'data/track1_tempo'/domain
        qtext=query_text(folder/'examples_train.jsonl',{r['qid'] for r in rows})
        corpus=read_documents(folder/'documents.jsonl',{d for r in rows for d in r['docs']})
        for r in rows:
            q=qtext[r['qid']]
            words=terms(q)
            subset.append(dict(r,query=q,excerpts=[evidence(corpus[d],words,'dispersed') for d in r['docs']]))
    save(branch/'inputs.private.json.gz',dict(rows=subset,seconds=perf_counter()-start))
    print('additional uncached documents',sum(len(r['docs']) for r in subset),flush=True)


def freeze(root,work):
    branch=work/'ordinary'
    if not (branch/'union.json.gz').exists():
        inference(root,branch,read(branch/'inputs.private.json.gz')['rows'],'union')
    new=read(branch/'union.json.gz')
    original=read(work/'union.json.gz')
    baseline=read(work/'predictions.json.gz')
    assert digest(baseline['rows'])==baseline['prediction_sha256']
    base={(r['domain'],r['qid']):r for r in baseline['rows']}
    choices=read(work/'conditional-frozen.json.gz')
    assert choices['sha256']==digest(choices['rows'])
    scores=defaultdict(dict)
    for bank in (new,original):
        for r in bank['rows']:
            b=scores[r['domain'],r['qid']]
            assert b.keys().isdisjoint(r['docs'])
            b.update(zip(r['docs'],zip(r['scores'],r['tokens'],strict=True),strict=True))
    rows=[]
    for f in choices['rows']:
        k=f['domain'],f['qid']
        b=base[k]
        head=b['head']
        raw={d:s[0] for d,s in scores[k].items()}
        ranks={'current':head}
        costs={}
        for arm in ('relevance','shallow'):
            slate=f['arms'][arm]
            decision=choose(head,slate,raw)
            if arm=='shallow':
                assert decision==b['decisions']['shallow']
            for gate,ok in decision['gate'].items():
                seq=head.copy()
                if ok:
                    seq[decision['pos']]=decision['entrant']
                ranks[arm+'/'+gate]=seq
            costs[arm]=sum(scores[k][d][1] for d in head[7:]+slate)
        rows.append(dict(size=b['size'],domain=k[0],qid=k[1],ranks=ranks,logical_tokens=costs))
    save(branch/'predictions.json.gz',dict(rows=rows,sha256=digest(rows),extra_inference=new['cost']))


def grade(root,work,output):
    packet=read(work/'ordinary/predictions.json.gz')
    assert digest(packet['rows'])==packet['sha256']
    gold=label_bank(packet['rows'],root/'data/track1_tempo',None,'reteco')
    by_panel=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    for r in packet['rows']:
        q,d,n=r['qid'],r['domain'],str(r['size'])
        scores={k:ndcg_at_k(seq,gold[d,q],10) for k,seq in r['ranks'].items()}
        for name in ('shallow','relevance'):
            delta=scores[name+'/median']-scores['current']
            counts[n][name+'_help']+=int(delta>0)
            counts[n][name+'_harm']+=int(delta<0)
            counts[n][name+'_tokens']+=r['logical_tokens'][name]
            scores[name+'_gain']=delta
        for gate in ('median','pair'):
            scores['paired/'+gate]=scores['relevance/'+gate]-scores['shallow/'+gate]
        for k,v in scores.items():
            by_panel[n][k].append((d,q,v))
    panels={n:{k:bootstrap(obs) for k,obs in measures.items()} for n,measures in by_panel.items()}
    save(output,dict(panels=panels,counts=counts,sha256=packet['sha256'],extra_inference=packet['extra_inference']))
    for n,g in panels.items():
        print(n,{k:round(g[k]['point'],6) for k in ('current','shallow/median','relevance/median','paired/median')})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('build','freeze','grade'))
    for flag in ('root','work','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    if args.stage=='build':
        build(args.root,args.work)
    elif args.stage=='freeze':
        freeze(args.root,args.work)
    else:
        if not args.output:
            parser.error('grading needs an output')
        grade(args.root,args.work,args.output)
