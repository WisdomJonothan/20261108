"""Measure answer-only vocabulary and copy-suppressed supervision on train discovery."""
import argparse
from collections import Counter, defaultdict
import gzip
from html import unescape
import json
from math import log, log1p, sqrt
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


def load(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:
        return json.load(f)


def write(path, obj):
    tmp=path.with_name(path.name+'.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8',compresslevel=1) as f:
        json.dump(obj,f,separators=(',',':'),allow_nan=False)
    tmp.replace(path)


def tokenize(text):
    text=re.sub(r'<(blockquote|code|pre)\b[^>]*>.*?</\1\s*>',' ',text,flags=re.I|re.S)
    text=re.sub(r'<[^>]+>',' ',text)
    text=re.sub(r'(?:https?://|www\.)\S+',' ',unescape(text),flags=re.I)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.lower())


def grams(words):
    return zip(words,words[1:],words[2:],words[3:],words[4:])


def residual_counts(words, exclude, shared=None):
    removed=set()
    if shared:
        for index,gram in enumerate(grams(words)):
            if gram in shared:
                removed.update(range(index,index+5))
    return Counter(t for i,t in enumerate(words) if i not in removed and t not in exclude)


def matched_ids(rows, answers):
    ordered=sorted((r['qid'] for r in rows),key=lambda q:(len(answers[q]),q))
    result={}
    even=len(ordered) if len(ordered)%2==0 else len(ordered)-3
    for i in range(0,max(0,even),2):
        left,right=ordered[i:i+2]
        result[left],result[right]=right,left
    tail=ordered[max(0,even):]
    for i,q in enumerate(tail):
        result[q]=tail[(i+1)%len(tail)]
    return result


def zscore(seq):
    vec=np.asarray(seq,dtype=float)
    return (vec-vec.mean())/vec.std() if vec.std()>1e-12 else np.zeros_like(vec)


def predict(root,work,frozen):
    grouped=defaultdict(list)
    for r in load(work/'inputs.private.json.gz')['rows']:
        if r['size']==450:
            grouped[r['domain']].append(r)
    records=[]
    start=perf_counter()
    for domain,rows in sorted(grouped.items()):
        base=root/'data/track1_tempo'/domain
        wanted={r['qid'] for r in rows}
        queries,answers={},{}
        with (base/'examples_train.jsonl').open(encoding='utf-8') as f:
            for line in f:
                r=json.loads(line)
                if r['id'] in wanted:
                    queries[r['id']]=tokenize(r['query'])
                    answers[r['id']]=tokenize('\n'.join(r['gold_answers']))
        placebo=matched_ids(rows,answers)
        needed={d for r in rows for d in r['top100']}
        corpus={}
        with (base/'documents.jsonl').open(encoding='utf-8') as f:
            for l in f:
                d=json.loads(l)
                if d['id'] in needed:
                    corpus[d['id']]=tokenize(d['content'])
        assert set(corpus)==needed and set(queries)==wanted
        for r in rows:
            q,docs=r['qid'],r['top100']
            freq=[Counter(corpus[d]) for d in docs]
            df=Counter(t for counts in freq for t in counts)
            idf={t:1+log(101/(1+n)) for t,n in df.items()}
            question,answer,fake=queries[q],answers[q],answers[placebo[q]]
            exclude=set(question)
            traces=defaultdict(list)
            for d,counts in zip(docs,freq):
                weights={t:log1p(n)*idf[t] for t,n in counts.items()}
                norm=sqrt(sum(w*w for w in weights.values()))
                matches=set(grams(corpus[d]))
                variants={'question':Counter(question),'answer':residual_counts(answer,exclude),
                          'masked':residual_counts(answer,exclude,matches),'placebo':residual_counts(fake,exclude,matches)}
                for name,terms in variants.items():
                    a={t:log1p(n)*idf[t] for t,n in terms.items() if t in idf}
                    den=norm*sqrt(sum(w*w for w in a.values()))
                    traces[name].append(sum(weights.get(t,0.)*w for t,w in a.items())/den if den else 0.)
            prior=zscore(1/np.log2(np.arange(2,102)))
            ranked={'adapted':docs}
            for arm,values in traces.items():
                order=np.argsort(-(prior+zscore(values)),kind='stable')
                ranked[arm]=[docs[i] for i in order]
            records.append(dict(domain=domain,qid=q,head=r['head'],rankings=ranked,
                                lexical_scores=traces,placebo_qid=placebo[q],answer_tokens=len(answer)))
        print('answer diagnostic',domain,len(records),flush=True)
    assert len(records)==450
    write(frozen,dict(rows=records,prediction_sha256=digest(records),seconds=perf_counter()-start))


def grade(root, frozen, output):
    from check_head_release import label_bank
    from test_support_anchors import bootstrap
    packet=load(frozen)
    assert digest(packet['rows'])==packet['prediction_sha256']
    gold=label_bank(packet['rows'],root/'data/track1_tempo',None,'reteco')
    metrics=defaultdict(list)
    for row in packet['rows']:
        q,d=row['qid'],row['domain']
        g=gold[d,q]
        measures={}
        for arm,ranking in row['rankings'].items():
            outsiders=[doc for doc in ranking if doc not in row['head']][:4]
            measures[arm]=dict(ndcg=ndcg_at_k(ranking,g,10),outside_recall=len(set(outsiders)&g)/len(g),
                              outside_hit=int(bool(set(outsiders)&g)))
        for arm,m in measures.items():
            for k,value in m.items():
                metrics[arm+'/'+k].append((d,q,value))
                metrics['masked_minus_'+arm+'/'+k].append((d,q,measures['masked'][k]-value))
    stats={k:bootstrap(v) for k,v in metrics.items()}
    eligible=all(stats['masked_minus_'+arm+'/ndcg']['point']>0 for arm in ('question','placebo'))
    write(output,dict(role='official training-answer teacher diagnostic only',questions=len(packet['rows']),
                      eligible=eligible,stats=stats,prediction_sha256=packet['prediction_sha256'],
                      unmatched=sum(r['qid']==r['placebo_qid'] for r in packet['rows']),
                      seconds=packet['seconds'],incremental_neural_calls=0))
    print({k:round(v['point'],5) for k,v in stats.items() if k.endswith('/ndcg')},'gate',eligible)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('predict','grade'))
    for flag in ('root','work','frozen','output'):
        parser.add_argument('--'+flag,type=Path,required=flag!='output')
    args=parser.parse_args()
    if args.stage=='predict':
        predict(args.root,args.work,args.frozen)
    else:
        if not args.output:
            parser.error('grading needs an output')
        grade(args.root,args.frozen,args.output)
