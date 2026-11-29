"""A controlled TimeQA-derived evidence-role comparison at a matched prompt budget."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np

from eval_evidence_preview_routing import digest, read, write


RELATION = {'P54':'team membership', 'P108':'employment', 'P69':'attendance at an educational institution',
            'P26':'marriage'}
STATES = ('support','refute','insufficient')
OPTIONS = {'support':'The stated period of that exact relationship includes the year.',
           'refute':'The stated period of that exact relationship places the year outside.',
           'insufficient':'The document does not state the period of that exact relationship.'}
YEAR = re.compile(r'(?:1[0-9]{3}|20[0-9]{2})')


def prepare(args, exclude_pages=(), relations=RELATION, salt='timeqa-evidence-role-20261129'):
    raw = args.source.read_bytes()
    mapped = defaultdict(list)
    for row in json.loads(raw):
        relation = row['type']
        if relation not in relations or row['link'] in exclude_pages:
            continue
        observed = []
        for bound, answers in row['questions']:
            if len(bound)!=2 or not all(YEAR.fullmatch(str(a)) for a in bound) or len(answers)!=1:
                continue
            a, b = map(int,bound)
            obj = answers[0]
            span = row['paras'][obj['para']][obj['from']:obj['end']].strip()
            if a+1<b and span==obj['answer'].strip() and 2<=len(span)<=72:
                observed.append((a,b,span))
        spans = sorted(set(observed))
        pairs = [(x,y) for i,x in enumerate(spans) for y in spans[i+1:] if x[1]<y[0] and x[2]!=y[2]]
        if not pairs:
            continue
        lo,hi = pairs[0]
        subject = row['paras'][0].strip()
        if not 2<=len(subject)<=90:
            continue
        year = (lo[0]+lo[1])//2
        relation_statement = f'The relationship in this record is {relations[relation]} between {subject} and {lo[2]}.'
        prompt = f'Does the particular recorded {relations[relation]} relationship between {subject} and {lo[2]} include the year {year}?'
        main = 'The period of this relationship is from {} through {}.'
        note = 'An unrelated archive item covers material from {} through {}.'
        docs = {'support':f'{relation_statement} {main.format(*lo[:2])} {note.format(*hi[:2])}',
                'refute':f'{relation_statement} {main.format(*hi[:2])} {note.format(*lo[:2])}',
                'insufficient':f'{relation_statement} The period of this relationship is unspecified. '
                               f'{note.format(*lo[:2])} A second unrelated item covers material from {hi[0]} through {hi[1]}.'}
        if Counter(docs['support'].split())!=Counter(docs['refute'].split()):
            raise ValueError('The interval exchange changed words')
        mapped[relation].append({'id':row['index'],'page':row['link'],'relation':relation,
                                 'intervals':[lo[:2],hi[:2]],'query':prompt,'docs':docs})
    pages = set()
    selected = []
    for kind,batch in sorted(mapped.items()):
        ordered = sorted(batch,key=lambda x:digest([salt,x['id']]))
        keep = []
        for row in ordered:
            if row['page'] in pages:
                continue
            pages.add(row['page'])
            keep.append(row)
            if len(keep)==24:
                break
        selected.extend(keep)
    if len(selected)<30:
        raise ValueError('Too few valid independent TimeQA pages')
    print('locked TimeQA families',dict(Counter(r['relation'] for r in selected)),digest(selected),flush=True)
    return {'inputs_sha256':digest(selected),'source_sha256':hashlib.sha256(raw).hexdigest(),'rows':selected}


def explicit_prompts(query,doc):
    base = f'Question\n{query}\n\nDocument\n{doc}\n\n'
    options = []
    orders = [STATES[i:]+STATES[:i] for i in range(3)]
    for order in orders:
        choices = '\n'.join(f'{i}. {OPTIONS[state]}' for i,state in enumerate(order))
        options.append(base+'Choose a verdict for the particular recorded relationship using only the document.\n'+choices)
    factored = [base+x+' Answer only yes or no.' for x in (
        'Does the document state the period of the exact relationship asked about? Ignore periods belonging only to unrelated records.',
        'Based on a period explicitly attached to the exact relationship asked about, is the requested year inside that period?',
        'Based on a period explicitly attached to the exact relationship asked about, is the requested year outside that period?')]
    return options,factored,orders


def run(args):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer

    packet = read(args.prepared)
    if packet['inputs_sha256']!=digest(packet['rows']):
        raise ValueError('Inputs changed')
    torch.set_num_threads(2)
    load_start = perf_counter()
    token = AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_time = perf_counter()-load_start
    choices = [token.encode(x,add_special_tokens=False) for x in ('0','1','2','no','yes')]
    if any(len(x)!=1 for x in choices):
        raise ValueError('Expected standard single-token verdicts')
    ids = [x[0] for x in choices]
    results, stages = [], defaultdict(list)

    def judge(prompts, labels, final):
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        rendered = [token.apply_chat_template([{'role':'user','content':s}],tokenize=False,
                                              add_generation_prompt=True)+final for s in prompts]
        x = token(rendered,add_special_tokens=False,return_tensors='pt',padding=True)
        nt = int(x['attention_mask'].sum())
        with torch.inference_mode():
            output = model(**x.to('cuda'),use_cache=False,logits_to_keep=1).logits[:,-1,labels].float().cpu().numpy()
        torch.cuda.synchronize()
        return output,{'inputs':len(prompts),'forwards':1,'tokens':nt,'seconds':perf_counter()-start,
                       'peak_mib':torch.cuda.max_memory_allocated()/2**20}

    for row in packet['rows']:
        observations = {}
        for state in STATES:
            direct,parts,orders = explicit_prompts(row['query'],row['docs'][state])
            logits,cost = judge(direct,ids[:3],'Decision: ')
            values,cost2 = judge(parts,ids[3:],'Answer: ')
            stages['direct'].append(cost)
            stages['factored'].append(cost2)
            aligned = [[float(l[order.index(z)]) for z in STATES] for order,l in zip(orders,logits)]
            single = np.mean(aligned,axis=0)
            diff = values[:,1]-values[:,0]
            identified,inside,outside = (1/(1+np.exp(-diff))).tolist()
            support = identified*inside*(1-outside)
            refute = identified*outside*(1-inside)
            factored = [support,refute,1-support-refute]
            observations[state] = {'direct_logits':aligned,'proof_logits':values.tolist(),
                                   'direct':STATES[int(np.argmax(single))],
                                   'factored':STATES[int(np.argmax(factored))]}
        results.append({k:row[k] for k in ('id','page','relation','intervals')} | {'decisions':observations})
        if len(results)%24==0:
            print('TimeQA scored',len(results),'/',len(packet['rows']),flush=True)
    work = {arm:{k:sum(x[k] for x in ss) for k in ('inputs','forwards','tokens','seconds')} |
                {'peak_mib':max(x['peak_mib'] for x in ss)} for arm,ss in stages.items()}
    return {'inputs_sha256':packet['inputs_sha256'],'source_sha256':packet['source_sha256'],
            'predictions_sha256':digest(results),'hardware':torch.cuda.get_device_name(),
            'checkpoint':args.model.name,'load_seconds':load_time,'work':work,'rows':results}


def evaluate(args):
    data = read(args.scores)
    rows = data['rows']
    if data['predictions_sha256']!=digest(rows):
        raise ValueError('Predictions changed')
    arms = ('direct','factored')
    results = {}
    arrays = {a:np.array([[r['decisions'][s][a]==s for s in STATES] for r in rows]) for a in arms}
    for a in arms:
        hits = arrays[a]
        results[a] = {'accuracy':float(hits.mean()),'all_three':float(hits.all(axis=1).mean()),
                      'recall':dict(zip(STATES,hits.mean(axis=0).tolist()))}
    rng = np.random.default_rng(20261129)
    a,b = arrays['direct'],arrays['factored']
    n=len(rows)
    samples=rng.integers(n,size=(5000,n))
    effects = {}
    for key,delta in (('accuracy',b.mean(axis=1)-a.mean(axis=1)),
                      ('all_three',b.all(axis=1).astype(int)-a.all(axis=1).astype(int))):
        effects[key]={'point':float(delta.mean()),'ci95':np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist()}
    print('TimeQA',n,results,effects,flush=True)
    return data | {'evaluation':{'families':n,'results':results,'effects':effects}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='stage',required=True)
    a,b,c=(sp.add_parser(n) for n in ('prepare','score','evaluate'))
    a.add_argument('--source',type=Path,required=True)
    for arg in ('prepared','model'):
        b.add_argument('--'+arg,type=Path,required=True)
    c.add_argument('--scores',type=Path,required=True)
    for stage in (a,b,c):stage.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error('Use a fresh output path')
    write(args.output,{'prepare':prepare,'score':run,'evaluate':evaluate}[args.stage](args))


if __name__=='__main__':
    main()
