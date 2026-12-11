"""Exchange two long retained excerpts for up to nine under the same prompt budget."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from math import log
from pathlib import Path
import re

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_head_evidence_gate import approves
from audit_live_pair_routing import TOKENIZER_SHA
from audit_retained_evidence_pair import decide, descriptor, key, prompt_for
from benchmark_pairwise_replacement_v2 import passages, terms
from build_maintained_shortlists import read_text
from conditional_residual_retrieval import save
from expand_actions3 import judge_inputs
from ir_metrics import ndcg_at_k
from score_anchor_inference import file_sha, load, write_checkpoint


def allocations(capacities, budget):
    assigned = [0]*len(capacities)
    while budget:
        active = [i for i,n in enumerate(assigned) if n<capacities[i]]
        if not active:
            break
        for i in active[:budget]:
            assigned[i]+=1
        budget-=min(budget,len(active))
    return assigned


def term_mass(text, offsets, weights):
    start = [o[0] for o in offsets]
    evidence = np.zeros(len(offsets))
    for match in re.finditer(r'\b\w+\b',text.lower()):
        value = weights.get(match.group(),0.)
        if value and start:
            i=max(0,bisect_right(start,match.start())-1)
            evidence[i]+=value
    return np.concatenate(([0.],np.cumsum(evidence)))


def exact_span(text, offsets, cumulative, length):
    if not length:
        return ''
    start = int(np.argmax(cumulative[length:]-cumulative[:-length]))
    return text[offsets[start][0]:offsets[start+length-1][1]].strip()


def lengths(tokenizer, row):
    prompts,_=judge_inputs(tokenizer,[row],prompt_builder=prompt_for('contribution'))
    return list(map(len,tokenizer(prompts,add_special_tokens=False)['input_ids']))


def balance(tokenizer, row, texts):
    before=row['current']
    retained=before[:7]+before[8:]
    vocab=terms(row['query'])
    windows=[passages(texts[d],vocab)[0] for d in retained]
    frequency=Counter(t for w in windows for t in terms(w))
    weights={t:1+log(10/(1+frequency[t])) for t in vocab}
    maps=tokenizer(windows,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
    cumulative=[term_mass(w,offsets,weights) for w,offsets in zip(windows,maps,strict=True)]
    baseline=lengths(tokenizer,row)
    budget=len(tokenizer.encode('\n'.join(row['retained']),add_special_tokens=False))
    sizes=allocations(list(map(len,maps)),max(0,budget-8))
    for attempt in range(budget+1):
        pieces=[exact_span(w,offsets,mass,count) for w,offsets,mass,count in zip(windows,maps,cumulative,sizes,strict=True)]
        proposed=row|{'retained':[s for s in pieces if s]}
        actual=lengths(tokenizer,proposed)
        extra=max(a-b for a,b in zip(actual,baseline,strict=True))
        if extra<=0:
            return proposed,dict(domain=row['domain'],qid=row['qid'],context_documents=[d for d,s in zip(retained,pieces,strict=True) if s],
                                 original_input_tokens=sum(baseline),input_tokens=sum(actual),maximum_prompt_tokens=max(actual))
        longest=int(np.argmax(sizes))
        sizes[longest]=max(0,sizes[longest]-extra)
    raise ValueError(f'Unable to match original prompt length for {key(row)}')


def prepare(args):
    from transformers import AutoTokenizer

    original,lock=load(args.source_fixture),load(args.source_lock)
    if (file_sha(args.source_fixture)!=lock['fixture_sha256'] or lock['smoke']
            or [descriptor(r) for r in original['rows']]!=lock['rows']):
        raise ValueError('Use the exact full baseline fixture')
    if file_sha(args.tokenizer/'tokenizer.json')!=TOKENIZER_SHA:
        raise ValueError('Use the same pinned tokenizer as the prior contribution run')
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True,padding_side='left')
    groups=defaultdict(list)
    for index,row in enumerate(original['rows']):
        groups[row['domain']].append((index,row))
    output=[None]*len(original['rows'])
    layout=[None]*len(original['rows'])
    for domain,population in groups.items():
        path=args.data_root/domain/'documents.jsonl'
        if file_sha(path)!=lock['sources'][domain]['documents.jsonl']:
            raise ValueError(f'Corpus differs from the paired comparison in {domain}')
        wanted={d for _,row in population for d in row['current'][:7]+row['current'][8:]}
        docs=read_text(path,wanted)
        for index,row in population:
            output[index],layout[index]=balance(tokenizer,row,docs)
        print(domain,len(population),'token-matched contexts',flush=True)
    write_checkpoint(args.fixture,{'rows':output})
    write_checkpoint(args.output,lock|dict(source_lock_sha256=file_sha(args.source_lock),fixture_sha256=file_sha(args.fixture),
                                           context_policy='breadth_nine',tokenizer_sha256=TOKENIZER_SHA,context_by_topic=layout))


def evaluate(args):
    from official.scorer import load_qrels

    broad,baseline,lock=load(args.predictions),load(args.baseline),load(args.source_lock)
    if (broad['lock_sha256']!=file_sha(args.source_lock) or baseline['lock_sha256']!=lock['source_lock_sha256']
            or broad['model_sha256']!=baseline['model_sha256'] or broad['tokenizer_sha256']!=baseline['tokenizer_sha256']
            or broad['batch']!=baseline['batch'] or broad['hardware']!=baseline['hardware'] or not(broad['pinned'] and baseline['pinned'])):
        raise ValueError('Candidate pairs or hardware recipe differ from the original experiment')
    if [descriptor(r) for r in broad['rows']]!=lock['rows'] or [descriptor(r) for r in baseline['rows']]!=lock['rows']:
        raise ValueError('The old and new retained-context trials must have the same candidates')
    labels={d:load_qrels(args.data_root/d/'qrels_train.txt') for d in {r['domain'] for r in lock['rows']}}
    contains={key(r):r for r in lock['context_by_topic']}
    if sum(c['prompt_tokens'] for c in broad['costs']['contribution'].values())!=sum(r['input_tokens'] for r in contains.values()):
        raise ValueError('Live prompt accounting differs from the matched budget lock')
    results=[]
    for short,long in zip(broad['rows'],baseline['rows'],strict=True):
        d,q=key(short)
        gold=labels[d][q]
        original=short['current']
        ranks=dict(current=original,first_two=decide(long,'contribution',approves),breadth=decide(short,'contribution',approves))
        results.append(dict(domain=d,qid=q,panel=short['panel'],rankings=ranks,
                            scores={a:ndcg_at_k(order,gold) for a,order in ranks.items()}))
    summaries={}
    for name in ('reserve-109','reserve-242','pooled'):
        rows=[row for row in results if name=='pooled' or row['panel']==name]
        ds=sorted({r['domain'] for r in rows})
        ix=[np.asarray([i for i,r in enumerate(rows) if r['domain']==d]) for d in ds]
        cluster=[dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],
                                                    *('doc:'+doc for doc in sorted(labels[d][q]))]) for d,q in map(key,rows)]
        arms=('current','first_two','breadth')
        values=np.array([[r['scores']['breadth']-r['scores'][a] for a in arms[:2]] for r in rows])
        estimates=paired_intervals(cluster,ix,values,ds,['breadth_vs_current','breadth_vs_first_two'])
        scores={arm:float(np.mean([np.mean([rows[i]['scores'][arm] for i in g]) for g in ix])) for arm in arms}
        summaries[name]=dict(questions=len(rows),scores=scores,paired=estimates,
                             edits={a:sum(r['rankings'][a]!=r['rankings']['current'] for r in rows) for a in arms})
    compare=('breadth_vs_current','breadth_vs_first_two')
    advances=(all(summaries[n]['paired']['estimates'][c]['point']>0 for n in ('reserve-109','reserve-242') for c in compare)
              and summaries['pooled']['paired']['estimates'][compare[1]]['shared_support_ci95'][0]>0)
    save(args.output,dict(records=results,panels=summaries,advance=advances,
                          prediction_sha256=file_sha(args.predictions),baseline_sha256=file_sha(args.baseline),
                          costs=broad['costs']['contribution']))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','score'))
    for name in ('data-root','source-lock','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    for name in ('source-fixture','tokenizer','fixture','predictions','baseline'):
        cli.add_argument(f'--{name}',type=Path)
    args=cli.parse_args()
    if args.output.exists() or args.stage=='prepare' and (not(args.source_fixture and args.tokenizer and args.fixture) or args.fixture.exists()):
        cli.error('Use new output paths and supply the source fixture and tokenizer for preparation')
    if args.stage=='score' and not(args.predictions and args.baseline):
        cli.error('Scoring requires both prediction files')
    (prepare if args.stage=='prepare' else evaluate)(args)


if __name__=='__main__':
    main()
