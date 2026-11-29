"""Prospective train-side evaluation of matched source-span removal in RETECO."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from html import unescape
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from fuse_scores import norm
from lib_reteco import read_jsonl, read_trec_run


HEAD, WIDTH, STRIDE = 4, 48, 24
DOC_WORDS, DOC_STEP = 160, 80
ARMS = ('base', 'standard', 'direct', 'raw_removal', 'matched_removal', 'reverse_placebo')
PRIMARY = ('direct', 'raw_removal')
RELEVANCE = ('Judge whether the passage gives concrete evidence that answers at least one requested event, '
             'fact, or temporal relation in the query. Evidence correcting a factual premise also counts. '
             'A restated question, a date about another event, or topical background alone is insufficient.')
TERM = re.compile(r'[a-z0-9]+')
YEAR = re.compile(r'\b(?:1[0-9]{3}|20[0-2][0-9])\b')
TAG = re.compile(r'<[^>]+>')


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def write(path, obj):
    with gzip.open(path, 'xt', encoding='utf-8', compresslevel=5) as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            sha.update(block)
    return sha.hexdigest()


def clean(text):
    return ' '.join(unescape(TAG.sub(' ', text)).split())


def normalized(text):
    return ' '.join(TERM.findall(clean(text).lower()))


def terms(text):
    return {word for word in TERM.findall(text.lower()) if len(word) >= 3 and word not in ENGLISH_STOP_WORDS}


def source_group(qid):
    first, sep, last = qid.rpartition('_')
    return first if sep and last.isdecimal() else qid


def quote(body, query):
    words = clean(body).split()
    options = [words[i:i+DOC_WORDS] for i in range(0, max(1, len(words)-DOC_WORDS+DOC_STEP), DOC_STEP)]
    vocab = terms(query)
    return max(map(' '.join, options), key=lambda s:len(terms(s)&vocab), default='')


def heldout(args):
    history = {r['id']:r['query'] for r in read_jsonl(args.data/'history'/'examples_train.jsonl')}
    old = {r['qid'] for path in args.archived_inputs for r in read(path)['per_query'] if r['domain']=='history'}
    dates = {r['qid'] for r in read(args.prior_dates)['per_query']}
    manual = {r['source_train_qid'] for r in json.loads(args.prior_manual.read_text(encoding='utf-8'))['cases']
              if r['domain']=='history'}
    # Access only the topic identifier from the older feature-table records.
    with args.prior_feature_table.open(encoding='utf-8') as stream:
        features = {json.loads(line)['qid'] for line in stream if line.strip()}
    provenance = {'archived_history': sorted(old), 'prior_date_window': sorted(dates),
                  'prior_review': sorted(manual), 'prior_feature_screen': sorted(features)}
    excluded = set().union(*provenance.values())
    if len(history)!=561 or len(old)!=233 or len(dates)!=86 or len(features)!=231 or not excluded <= history.keys():
        raise ValueError('The archived populations or official History split changed')
    families = {source_group(q) for q in excluded}
    normalized_excluded = {normalized(history[q]) for q in excluded}
    kept = {q:clean(text) for q,text in sorted(history.items())
            if source_group(q) not in families and normalized(text) not in normalized_excluded}
    return kept, provenance | {'excluded_after_group_and_text_check':sorted(history.keys()-kept.keys())}


def prepare(args):
    start = perf_counter()
    queries, exclusions = heldout(args)
    dense, ce = read_trec_run(args.dense), read_trec_run(args.ce)
    priors = {}
    for qid in queries:
        docs = [d for _,_,d in dense[qid][:100]]
        ce_scores = {d:s for _,s,d in ce[qid]}
        if len(set(docs))!=100 or ce_scores.keys()!=set(docs):
            raise ValueError(f'{qid} does not have matching dense and CE top 100')
        values = norm([s for _,s,_ in dense[qid][:100]],'z') + norm([ce_scores[d] for d in docs],'z')
        priors[qid] = [d for d,_ in sorted(zip(docs,values), key=lambda v:-v[1])[:10]]
    needed = {d for ranking in priors.values() for d in ranking[:HEAD]}
    found = {}
    with (args.data/'history'/'documents.jsonl').open(encoding='utf-8') as f:
        for line in f:
            doc = json.loads(line)
            if doc['id'] in needed:
                found[doc['id']] = doc['content']
                if found.keys()==needed:
                    break
    if found.keys()!=needed:
        raise ValueError(f'Missing {len(needed-found.keys())} archived source documents')
    rows = [{'qid':q,'source_group':source_group(q),'query':queries[q],'start':priors[q],
             'excerpts':[quote(found[d],queries[q]) for d in priors[q][:HEAD]]} for q in sorted(queries)]
    manifest = [{'qid':r['qid'],'source_group':r['source_group'],'start':r['start'],
                 'query_hash':digest(r['query']),'excerpt_hashes':[digest(x) for x in r['excerpts']]} for r in rows]
    print('locked topics',len(rows),'source groups',len({r['source_group'] for r in rows}),
          'input SHA-256',digest(rows),flush=True)
    return {'protocol_sha256':file_hash(args.protocol),'input_sha256':digest(rows),'manifest':manifest,
            'run_hashes':{'dense':file_hash(args.dense),'zero_shot_bge':file_hash(args.ce)},
            'exclusions':exclusions,'prepare_seconds':perf_counter()-start,'rows':rows}


def span_starts(n):
    if n < 2*WIDTH:
        return []
    return sorted(set(range(0,n-WIDTH+1,STRIDE))|{n-WIDTH})


def counter_metrics(prompts, batches, tokens, elapsed, peak):
    return {'prompts':prompts,'gpu_forwards':batches,'input_tokens':tokens,
            'seconds':elapsed,'peak_allocated_mib':peak}


def simple_z(values):
    sd = float(np.std(values))
    return (values-np.mean(values))/max(sd,1e-8)


def pick(start, scores):
    winner = max(range(HEAD),key=lambda j:scores[j])
    output = start.copy()
    output[0],output[winner] = output[winner],output[0]
    return output


def ranks(start, docs):
    prior = simple_z(np.array([1/np.log2(i+2) for i in range(HEAD)]))
    standard = np.array([d['standard'] for d in docs])
    direct = np.array([d['direct'] for d in docs])
    spread = max(float(direct.std()),1e-8)
    baseline = prior+simple_z(direct)
    raw = np.array([d['direct']-d.get('remove_selected',d['direct']) for d in docs])
    matched = np.array([d.get('remove_control',d['direct'])-d.get('remove_selected',d['direct']) for d in docs])
    return {'base':start,'standard':pick(start,prior+simple_z(standard)), 'direct':pick(start,baseline),
            'raw_removal':pick(start,baseline+np.clip(raw/spread,-1,1)),
            'matched_removal':pick(start,baseline+np.clip(matched/spread,-1,1)),
            'reverse_placebo':pick(start,baseline+np.clip(-matched/spread,-1,1))}


def score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from eval_balanced_evidence_pairs import QwenScorer
    from run_qwen3_rerank import INSTRUCT

    packet = read(args.prepared)
    rows = packet.pop('rows')
    if packet['input_sha256'] != digest(rows) or packet['protocol_sha256'] != file_hash(args.protocol):
        raise ValueError('The locked inputs or protocol changed')
    torch.set_num_threads(2)
    load_start = perf_counter()
    verifier = QwenScorer(args.verifier)
    tok = verifier.token
    selector_tok = AutoTokenizer.from_pretrained(args.selector,local_files_only=True)
    selector = AutoModelForSequenceClassification.from_pretrained(
        args.selector,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    loading = perf_counter()-load_start
    start = perf_counter()
    marker = tok.encode('[text omitted]',add_special_tokens=False)
    items, span_inputs = [], []
    for r in rows:
        qids = tok.encode(r['query'],add_special_tokens=False)
        if len(qids)>128:
            qids = qids[:64]+qids[-64:]
        q = tok.decode(qids,skip_special_tokens=True)
        prefixes = {key:verifier.prefix+tok.encode(f'<Instruct>: {instruction}\n<Query>: {q}\n<Document>: ',
                                                     add_special_tokens=False)
                    for key,instruction in (('direct',RELEVANCE),('standard',INSTRUCT))}
        longest = max(map(len,prefixes.values()))
        doc_cap = 512-longest-len(verifier.suffix)
        for d in r['excerpts']:
            tokens = tok.encode(d,add_special_tokens=False)[:doc_cap]
            starts = span_starts(len(tokens))
            spans = [tok.decode(tokens[s:s+WIDTH]) for s in starts]
            span_inputs.extend((q,s) for s in spans)
            items.append({'starts':starts,'prefixes':prefixes,'doc':tokens,'q_terms':terms(q),'spans':spans})
    encoding = perf_counter()-start

    def timed(data, batch, forward):
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        values, tokens, batches = [],0,0
        with torch.inference_mode():
            for i in range(0,len(data),batch):
                logits, length = forward(data[i:i+batch])
                values.extend(logits)
                tokens += length
                batches += 1
        torch.cuda.synchronize()
        return values,counter_metrics(len(data),batches,tokens,perf_counter()-started,
                                      torch.cuda.max_memory_allocated()/2**20)

    def select_forward(part):
        q,d = zip(*part)
        x = selector_tok(list(q),list(d),padding=True,truncation=True,max_length=512,return_tensors='pt')
        tokens = int(x['attention_mask'].sum())
        return selector(**x.to('cuda')).logits[:,0].float().tolist(),tokens

    def verify_forward(ids):
        x = tok.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
        out = verifier.model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
        return (out[:,verifier.yes]-out[:,verifier.no]).tolist(),sum(map(len,ids))

    values, selector_cost = timed(span_inputs,32,select_forward)
    selection = iter(values)
    requests = defaultdict(list)
    for j,item in enumerate(items):
        doc, prefixes = item['doc'],item['prefixes']
        for arm,prefix in prefixes.items():
            requests[arm].append((j,prefix+doc+verifier.suffix))
        starts, spans = item['starts'],item['spans']
        ranking = [next(selection) for _ in starts]
        item['windows'] = [{'start':s,'mini_lm':v} for s,v in zip(starts,ranking)]
        item['input_sha256'] = digest(doc)
        if not ranking:
            continue
        top = max(range(len(starts)),key=lambda i:ranking[i])
        lexical = [len(terms(w)&item['q_terms']) for w in spans]
        year_count = [len(YEAR.findall(text)) for text in spans]
        a = starts[top]
        others = [i for i,s in enumerate(starts) if abs(s-a)>=WIDTH and abs(lexical[i]-lexical[top])<=1
                  and abs(year_count[i]-year_count[top])<=1]
        if not others:
            continue
        foil = min(others,key=lambda i:(abs(lexical[i]-lexical[top]),abs(year_count[i]-year_count[top]),
                                       abs(starts[i]-a),starts[i]))
        b = starts[foil]
        item['match'] = {'selected':a,'control':b,'width':WIDTH,
                         'query_terms':[lexical[top],lexical[foil]],'years':[year_count[top],year_count[foil]]}
        for arm,s in (('remove_selected',a),('remove_control',b)):
            ids = prefixes['direct']+doc[:s]+marker+doc[s+WIDTH:]+verifier.suffix
            requests[arm].append((j,ids))
    if next(selection,None) is not None:
        raise ValueError('Selector responses were not accounted for')
    work = {'selector':selector_cost}
    for arm,hold in requests.items():
        if not all(len(ids)<=512 for _,ids in hold):
            raise ValueError('Prepared token sequences exceed the preregistered budget')
        logits,work[arm] = timed([ids for _,ids in hold],12,verify_forward)
        for (j,ids),v in zip(hold,logits):
            items[j][arm] = v
            items[j].setdefault('scorer_input_hashes',{})[arm] = digest(ids)
    logged = []
    for i,r in enumerate(rows):
        selected = [{k:v for k,v in d.items() if k not in ('starts','spans','q_terms','prefixes','doc')}
                    for d in items[i*HEAD:(i+1)*HEAD]]
        logged.append({'qid':r['qid'],'source_group':r['source_group'],'docs':selected,
                       'rankings':ranks(r['start'],selected)})
    rank_hash = digest([(r['qid'],r['rankings']) for r in logged])
    print('fixed rank SHA-256',rank_hash,', model-stage counts', {k:c['prompts'] for k,c in work.items()},flush=True)
    return packet | {'models':{'selector':args.selector.name,'verifier':args.verifier.name},
                     'gpu':torch.cuda.get_device_name(),'load_seconds':loading,'tokenize_seconds':encoding,
                     'work':work,'rank_sha256':rank_hash,'scored':logged}


def paired(rows, target, baseline, rng):
    by_group = defaultdict(list)
    for r in rows:
        by_group[r['source_group']].append(r['scores'][target]-r['scores'][baseline])
    gains = np.array([sum(x) for _,x in sorted(by_group.items())])
    sizes = np.array([len(x) for _,x in sorted(by_group.items())])
    n = len(gains)
    effect = float(gains.sum()/sizes.sum())
    sample = rng.integers(n,size=(10000,n))
    boot = gains[sample].sum(axis=1)/sizes[sample].sum(axis=1)
    wild = (2*rng.integers(2,size=(20000,n),dtype=np.int8)-1)@gains
    p = (1+int((abs(wild)>=abs(gains.sum())-1e-14).sum()))/(1+len(wild))
    return {'delta':effect,'ci95':np.quantile(boot,[.025,.975]).tolist(),'p':p,
            'minimum_source_omission':float(np.min((gains.sum()-gains)/(sizes.sum()-sizes))),
            'improved':sum(r['scores'][target]>r['scores'][baseline]+1e-12 for r in rows),
            'harmed':sum(r['scores'][target]<r['scores'][baseline]-1e-12 for r in rows)}


def evaluate(args):
    from coverage_cf_bound import ndcg10, read_qrels, read_steps

    cache = read(args.scores)
    rows = cache['scored']
    if (cache['protocol_sha256']!=file_hash(args.protocol) or
            cache['rank_sha256']!=digest([(r['qid'],r['rankings']) for r in rows])):
        raise ValueError('The protocol or pre-label rankings changed')
    if {r['qid'] for r in rows} & set(cache['exclusions']['excluded_after_group_and_text_check']):
        raise ValueError('Prior topic leakage into the confirmation set')
    refs = read_qrels(args.data/'history'/'qrels_train.txt')
    steps = read_steps(args.data/'history'/'qrels_steps_train.txt')
    signs = defaultdict(list)
    for row in rows:
        q = row['qid']
        gold = refs[q]
        row['scores'] = {a: ndcg10(v,gold) for a,v in row['rankings'].items()}
        source = row['rankings']['base']
        row['oracle_gain'] = max(ndcg10(pick(source,[j==i for j in range(HEAD)]),gold)
                                 for i in range(HEAD))-row['scores']['base']
        for i,d in enumerate(row['docs']):
            if 'match' in d:
                group = 'judged_positive' if source[i] in gold else 'benchmark_zero'
                signs[group].append(d['remove_control']-d['remove_selected'])
    rng = np.random.default_rng(20261129)
    comparisons = {name:paired(rows,'matched_removal',name,rng) for name in (*PRIMARY,'base','reverse_placebo','standard')}
    prev = 0.
    for i,name in enumerate(sorted(PRIMARY,key=lambda a:comparisons[a]['p'])):
        prev = max(prev,min(1.,(len(PRIMARY)-i)*comparisons[name]['p']))
        comparisons[name]['holm_p'] = prev
    passed = (comparisons['direct']['delta']>=.005 and
              all(comparisons[a]['delta']>0 and comparisons[a]['holm_p']<.05 for a in PRIMARY))
    annotated = [r for r in rows if steps[r['qid']]]
    coverage = {a:mean(mean(bool(set(r['rankings'][a][:k])&p) for p in steps[r['qid']].values())
                       for r in annotated) for a in ARMS for k in (3,)} if annotated else {}
    summary = {'topics':len(rows),'source_groups':len({r['source_group'] for r in rows}),
               'ndcg10':{a:mean(r['scores'][a] for r in rows) for a in ARMS},'comparisons':comparisons,
               'confirmation_passed':passed,'mean_oracle_gain':mean(r['oracle_gain'] for r in rows),
               'oracle_improvable':sum(r['oracle_gain']>1e-12 for r in rows),
               'annotated_topics':len(annotated),'step_coverage_at3':coverage,
               'match':{status:{'n':len(values),'mean':mean(values),'positive_change':sum(v>0 for v in values)}
                        for status,values in sorted(signs.items())}}
    print('confirmation',json.dumps(summary,ensure_ascii=False),flush=True)
    return cache | {'evaluation':summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    stages = ap.add_subparsers(dest='stage',required=True)
    p = stages.add_parser('prepare')
    p.add_argument('--archived-inputs',type=Path,nargs=3,required=True)
    for a in ('data','dense','ce','prior-dates','prior-manual','prior-feature-table'):
        p.add_argument(f'--{a}',type=Path,required=True)
    s = stages.add_parser('score')
    for a in ('prepared','verifier','selector'):
        s.add_argument(f'--{a}',type=Path,required=True)
    e = stages.add_parser('evaluate')
    for a in ('scores','data'):
        e.add_argument(f'--{a}',type=Path,required=True)
    for c in (p,s,e):
        c.add_argument('--protocol',type=Path,required=True)
        c.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error('Use a fresh output path')
    write(args.output,{'prepare':prepare,'score':score,'evaluate':evaluate}[args.stage](args))


if __name__=='__main__':
    main()
