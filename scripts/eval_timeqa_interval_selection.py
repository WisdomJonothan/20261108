"""Identify the relationship's source interval before evaluating a requested year."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from eval_evidence_preview_routing import digest, read, write
from eval_timeqa_evidence_roles import RELATION, STATES, explicit_prompts, prepare


EXTRA={'P39':'holding a position or office','P102':'political party membership'}
PERIOD=re.compile(r'from (\d{4}) through (\d{4})')
TAIL=re.compile(r' include the year (\d{4})\?$')
ARMS=('direct','visible_year','hidden_year')


def build(args):
    excluded={r['page'] for r in read(args.previous)['rows']}
    out=prepare(args,excluded,RELATION|EXTRA,'timeqa-interval-selection-20261129')
    for r in out['rows']:
        if int(digest(['order',r['id']]),16)%2:
            r['docs']={label:' '.join((tail.rstrip(),head.rstrip()))
                       for label,doc in r['docs'].items()
                       for head,tail in [(doc[:doc.index('An unrelated archive item')],
                                          doc[doc.index('An unrelated archive item'):])]}
    out['inputs_sha256']=digest(out['rows'])
    out['excluded_pages_sha256']=digest(sorted(excluded))
    return out


def located(query,doc,visible):
    year=TAIL.search(query)
    if not year:
        raise ValueError('Missing target year')
    intervals=[(int(a),int(b)) for a,b in PERIOD.findall(doc)]
    if len(intervals)!=2:
        raise ValueError('Expected exactly two mentioned intervals')
    claim=query if visible else query[:year.start()].removeprefix('Does the particular recorded ') + '.'
    base=f'Target relationship\n{claim}\n\nSource document\n{doc}\n\n'
    alternatives=('No stated interval belongs to the target relationship.',
                  f'The first stated interval ({intervals[0][0]} through {intervals[0][1]}).',
                  f'The second stated interval ({intervals[1][0]} through {intervals[1][1]}).')
    orders=[(i,(i+1)%3,(i+2)%3) for i in range(3)]
    prompts=[base+'Which interval is explicitly attached to that relationship? Choose only the option number.\n'+
             '\n'.join(f'{j}. {alternatives[v]}' for j,v in enumerate(order)) for order in orders]
    return prompts,orders,intervals,int(year[1])


def score(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    bundle=read(args.prepared)
    if digest(bundle['rows'])!=bundle['inputs_sha256']:
        raise ValueError('Inputs changed')
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side='left')
    start=perf_counter()
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_time=perf_counter()-start
    encoded=[tok.encode(str(i),add_special_tokens=False) for i in range(3)]
    if any(len(i)!=1 for i in encoded):
        raise ValueError('Expected single-token options')
    ids=[i[0] for i in encoded]
    work=defaultdict(list)

    def measure(prompts,orders,arm):
        torch.cuda.reset_peak_memory_stats()
        t=perf_counter()
        texts=[tok.apply_chat_template([{'role':'user','content':p}],tokenize=False,
                                       add_generation_prompt=True)+'Decision: ' for p in prompts]
        batch=tok(texts,add_special_tokens=False,return_tensors='pt',padding=True)
        count=int(batch['attention_mask'].sum())
        with torch.inference_mode():
            raw=model(**batch.to('cuda'),use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().cpu().numpy()
        torch.cuda.synchronize()
        work[arm].append({'inputs':3,'batches':1,'tokens':count,'seconds':perf_counter()-t,
                          'peak_mib':torch.cuda.max_memory_allocated()/2**20})
        return np.mean([[float(v[order.index(i)]) for i in range(3)] for order,v in zip(orders,raw)],axis=0).tolist()

    results=[]
    for case in bundle['rows']:
        rows={}
        for state in STATES:
            q,d=case['query'],case['docs'][state]
            first,_,permutation=explicit_prompts(q,d)
            plain=measure(first,[[STATES.index(v) for v in o] for o in permutation],'direct')
            row={'direct':STATES[int(np.argmax(plain))],'direct_logits':plain}
            for arm in ARMS[1:]:
                prompts,order,intervals,year=located(q,d,arm=='visible_year')
                values=measure(prompts,order,arm)
                i=int(np.argmax(values))
                row[arm]='insufficient' if i==0 else ('support' if intervals[i-1][0]<=year<=intervals[i-1][1] else 'refute')
                row[arm+'_index']=i
                row[arm+'_logits']=values
            row['intervals']=intervals
            row['year']=year
            rows[state]=row
        results.append({k:case[k] for k in ('id','page','relation')}|{'verdicts':rows})
        if len(results)%24==0:print('Interval cases',len(results),'/',len(bundle['rows']),flush=True)
    cost={arm:{k:sum(s[k] for s in stages) for k in ('inputs','batches','tokens','seconds')} |
              {'peak_mib':max(s['peak_mib'] for s in stages)} for arm,stages in work.items()}
    return {k:v for k,v in bundle.items() if k!='rows'}|{'hardware':torch.cuda.get_device_name(),
            'checkpoint':args.model.name,'load_seconds':load_time,'rank_hash':digest(results),'work':cost,'rows':results}


def evaluate(args):
    saved=read(args.scores)
    rows=saved['rows']
    if digest(rows)!=saved['rank_hash']:
        raise ValueError('Predictions changed')
    n=len(rows)
    hits={arm:np.array([[r['verdicts'][state][arm]==state for state in STATES] for r in rows]) for arm in ARMS}
    summary={a:{'accuracy':float(x.mean()),'all_three':float(x.all(axis=1).mean()),
                'recall':dict(zip(STATES,x.mean(axis=0).tolist()))} for a,x in hits.items()}
    boot=np.random.default_rng(20261129).integers(n,size=(5000,n))
    effects={}
    for ref in ('visible_year','direct'):
        d=hits['hidden_year'].mean(axis=1)-hits[ref].mean(axis=1)
        repair=hits['hidden_year'].all(axis=1).astype(int)-hits[ref].all(axis=1).astype(int)
        effects[ref]={k:{'point':float(v.mean()),'ci95':np.quantile(v[boot].mean(axis=1),[.025,.975]).tolist()}
                      for k,v in (('accuracy',d),('all_three',repair))}
    print('fresh TimeQA families',n,summary,effects,flush=True)
    return saved|{'evaluation':{'families':n,'summary':summary,'contrasts':effects}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='stage',required=True)
    a,b,c=(sp.add_parser(n) for n in ('prepare','score','evaluate'))
    for m,keys in ((a,('source','previous')),(b,('prepared','model')),(c,('scores',))):
        for key in keys:m.add_argument('--'+key,type=Path,required=True)
        m.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a new output path')
    write(args.output,{'prepare':build,'score':score,'evaluate':evaluate}[args.stage](args))


if __name__=='__main__':
    main()
