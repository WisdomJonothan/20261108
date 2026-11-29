"""Compare real revision-span marks against identical marks on unchanged words."""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import combinations
import json
from math import log
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from eval_evidence_preview_routing import digest, read, write


WORD = re.compile(r'\w+')
TOKEN = re.compile(r'\S+')
YE = r'(?:1[0-9]{3}|20[0-9]{2})'
DAY = r'(?:[012]?\d|3[01])(?:st|nd|rd|th)?'
MONTHS = 'january february march april may june july august september october november december'.split()
MONTH_NUMBER = {m: i for i,m in enumerate(MONTHS, 1)} | {m[:3]: i for i,m in enumerate(MONTHS, 1)} | {'sept': 9}
MONTH = '(?:' + '|'.join(sorted(MONTH_NUMBER,key=len,reverse=True)) + ')'
DATE = re.compile(
    rf'\b(?P<iso>{YE}-[01]\d-[0-3]\d)\b|\b(?P<m1>{MONTH})\.?\s+(?P<d1>{DAY})\b'
    rf'(?:\s*,?\s+(?P<y1>{YE}))?|\b(?P<d2>{DAY})\s+(?P<m2>{MONTH})\b(?:\s*,?\s+(?P<y2>{YE}))?'
    rf'|\b(?P<m3>{MONTH})\s+(?P<y3>{YE})\b|\b(?P<year>{YE})\b', re.I)
ARMS = ('direct', 'diff', 'placebo')
SUPPORT = 'SUPPORTS'
OTHER = {'REFUTES', 'NOT ENOUGH INFO'}


def tags(text):
    vals = {}
    for v in DATE.finditer(text):
        g = v.groupdict()
        month = g['m1'] or g['m2'] or g['m3']
        d = g['d1'] or g['d2']
        year = g['year'] or g['y1'] or g['y2'] or g['y3']
        m = MONTH_NUMBER.get(month.lower()) if month else None
        day = int(re.match(r'\d+',d).group()) if d else None
        if g['iso']:
            year, m, day = g['iso'].split('-')
            m, day = int(m), int(day)
        if year:
            vals['y:'+year] = 1
        if m and day and 1 <= m <= 12 and 1 <= day <= 31:
            vals[f'md:{m}-{day}'] = 2
            if year:
                vals[f'date:{year}-{m}-{day}'] = 4
        elif m and year and 1 <= m <= 12:
            vals[f'ym:{year}-{m}'] = 2
    return vals


def date_mask(text):
    return ' '.join(WORD.findall(DATE.sub(' DATEVALUE ',text).casefold()))


def sep(a, b):
    return a[1] <= b[0] or b[1] <= a[0]


def make_bindings(texts):
    words = [list(TOKEN.finditer(t)) for t in texts]
    if any(not 12 <= len(w) <= 166 for w in words):
        return None
    seq = [[m.group().casefold() for m in doc] for doc in words]
    align = SequenceMatcher(None, *seq, autojunk=False)
    ratio = align.ratio()
    if ratio < .82:
        return None
    codes = align.get_opcodes()
    delta = [(a,b,c,d) for k,a,b,c,d in codes if k != 'equal']
    if not delta:
        return None
    change = [(delta[0][i],delta[-1][i+1]) for i in (0,2)]
    # When a revision inserts text, anchor the zero-width side to one original word.
    change = [(a,b) if a < b else (min(a,len(w)-1),min(a,len(w)-1)+1) for (a,b),w in zip(change,words)]
    n, m = [b-a for a,b in change]
    if max(n,m) > 16 or min(n,m) < 1:
        return None
    options = []
    for name,a,b,c,d in codes:
        if name != 'equal':
            continue
        for x in range(b-a-max(n,m)+1):
            paired = [(a+x,a+x+n),(c+x,c+x+m)]
            if all(sep(p,q) for p,q in zip(change,paired)):
                distance = sum(abs(sum(p)-sum(q)) for p,q in zip(change,paired))
                options.append((distance,paired))
    if not options:
        return None
    placebo = min(options)[1]
    def offsets(selection):
        return [[w[a].start(), w[b-1].end()] for w,(a,b) in zip(words,selection)]
    return {'ratio': ratio, 'diff': offsets(change), 'placebo': offsets(placebo), 'widths': [n,m]}


def release(path):
    bycase, pages = defaultdict(list), set()
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if row.get('page'):
                pages.add(row['page'].casefold())
            if (row.get('revision_type') == 'real' and row.get('page') and row.get('case_id') and
                    row.get('label') in OTHER | {SUPPORT} and row.get('claim') and row.get('evidence')):
                bycase[row['case_id']].append(row)
    return bycase, pages


def build_family(cid, rows):
    page = rows[0]['page']
    if any(r['page'].casefold() != page.casefold() for r in rows):
        return None
    table = defaultdict(set)
    for r in rows:
        if tags(r['claim']):
            table[r['claim'],r['evidence']].add(r['label'])
    docs = sorted({e for _,e in table},key=lambda x:digest([cid,'source',x]))
    claims = sorted({q for q,_ in table},key=lambda x:digest([cid,'claim',x]))
    for a,b in combinations(docs,2):
        left, right = [], []
        for q in claims:
            s0,s1 = table[q,a], table[q,b]
            if s0 == {SUPPORT} and len(s1) == 1 and s1 <= OTHER:
                left.append((q,next(iter(s1))))
            if s1 == {SUPPORT} and len(s0) == 1 and s0 <= OTHER:
                right.append((q,next(iter(s0))))
        if not left or not right:
            continue
        box = make_bindings([a,b])
        if not box or any(not tags(text) for text in (a,b)):
            continue
        (q0,n0),(q1,n1) = left[0], right[0]
        if max(len(q0.split()),len(q1.split())) > 100:
            continue
        flipped = int(digest([cid,'question-order']),16) % 2
        qs, targets, negative = [q0,q1], [0,1], [n0,n1]
        if flipped:
            qs,targets,negative = qs[::-1],targets[::-1],negative[::-1]
        keys = {'case_id':cid,'page':page,'claims':qs,'docs':[a,b],'alignment':box}
        truth = {'case_id':cid,'correct':targets,'alternative_label':negative,
                 'same_dates':tags(a).keys() == tags(b).keys(), 'date_only_claim_change':date_mask(q0)==date_mask(q1) and tags(q0)!=tags(q1)}
        return keys, truth
    return None


def sha_file(path):
    h = sha256()
    with path.open('rb') as source:
        for x in iter(lambda:source.read(1024**2),b''):
            h.update(x)
    return h.hexdigest()


def prepare(args):
    start = perf_counter()
    dev, old_pages = release(args.development)
    candidates, test_pages = release(args.test)
    selected, gold, seen = [], [], set()
    audit = Counter()
    for cid, group in dev.items():
        pair = build_family(cid,group)
        if pair:
            audit['eligible_cases'] += 1
            audit['same_date_cases'] += pair[1]['same_dates']
            audit['date_only_claims'] += pair[1]['date_only_claim_change']
    reject = Counter()
    for cid in sorted(candidates,key=lambda key:digest(['native-revision-v1',key])):
        group = candidates[cid]
        p = group[0]['page'].casefold()
        if p in old_pages:
            reject['page_also_in_dev'] += 1
            continue
        if p in seen:
            reject['page_already_sampled'] += 1
            continue
        pair = build_family(cid,group)
        if not pair:
            reject['ineligible_case'] += 1
            continue
        selected.append(pair[0])
        gold.append(pair[1])
        seen.add(p)
        if len(selected) >= args.max_cases:
            break
    fp = digest(selected)
    print('VitaminC audit dev',dict(audit),'test selected',len(selected),'test rejection counts',dict(reject),
          'same dates',sum(r['same_dates'] for r in gold),'date-only claims', sum(r['date_only_claim_change'] for r in gold),fp,flush=True)
    if len(selected) < 30:
        raise ValueError('Fewer than 30 source-disjoint real revision cases')
    write(args.truth, {'input_sha256':fp,'labels_sha256':digest(gold),'rows':gold})
    return {'input_sha256':fp,'rows':selected,'data_sha256':{'dev':sha_file(args.development),'test':sha_file(args.test)},
            'dev_audit':dict(audit),'dev_pages':len(old_pages),'test_pages':len(test_pages),
            'selection_rejections':dict(reject),'prepare_seconds':perf_counter()-start}


def with_marks(text, span):
    a,b = span
    return text[:a]+'[['+text[a:b]+']]'+text[b:]


def prompts(claim, docs):
    layout, owners = [], []
    for idx in ([0,1],[1,0]):
        for choice in ([0,1],[1,0]):
            header = (f'Claim\n{claim}\n\nEvidence A\n{docs[idx[0]]}\n\nEvidence B\n{docs[idx[1]]}\n\n'
                      'Which evidence explicitly supports the exact claim under its stated conditions, including time? '
                      'Square brackets, if present, point to a span for inspection. Use the entire passage. Choose only the option number.\n')
            opts = ['Evidence A','Evidence B']
            layout.append(header+'\n'.join(f'{j}. {opts[k]}' for j,k in enumerate(choice)))
            owners.append([idx[k] for k in choice])
    return layout, owners


def lexical(claim, docs):
    baskets = [Counter(w for w in WORD.findall(d.casefold()) if w not in ENGLISH_STOP_WORDS) for d in docs]
    terms = set(WORD.findall(claim.casefold())) - ENGLISH_STOP_WORDS
    avg = max(1.,mean(sum(x.values()) for x in baskets))
    values = [sum(log(1+ (2.5-sum(t in v for v in baskets))/(.5+sum(t in v for v in baskets))) *
                  2.2*c[t]/(c[t]+1.2*(.25+.75*sum(c.values())/avg)) for t in terms if t in c) for c in baskets]
    return values[0]-values[1]


def open_checkpoint(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(2)
    t0 = perf_counter()
    tok = AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_time = perf_counter()-t0
    ids = [tok.encode(str(i),add_special_tokens=False) for i in range(2)]
    if not all(len(x)==1 for x in ids):
        raise ValueError('Expected both options to be single tokens')
    ids = [x[0] for x in ids]

    def infer(build):
        torch.cuda.reset_peak_memory_stats()
        t0 = perf_counter()
        text, layout = build()
        ready = [tok.apply_chat_template([{'role':'user','content':s}],tokenize=False,
                                        add_generation_prompt=True)+'Decision: ' for s in text]
        x = tok(ready,return_tensors='pt',padding=True,add_special_tokens=False)
        nt = int(x['attention_mask'].sum())
        with torch.inference_mode():
            y = model(**x.to('cuda'),use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().cpu().tolist()
        torch.cuda.synchronize()
        values = [v[o.index(0)]-v[o.index(1)] for v,o in zip(y,layout)]
        return {'margins':values,'mean':mean(values),'work':{'inputs':4,'forwards':1,'tokens':nt,
                 'seconds':perf_counter()-t0,'peak_mib':torch.cuda.max_memory_allocated()/2**20}}

    return infer,torch.cuda.get_device_name(),load_time


def score(args):
    packet = read(args.prepared)
    if digest(packet['rows']) != packet['input_sha256']:
        raise ValueError('Locked revision inputs changed')
    infer, hardware, load_time = open_checkpoint(args.model)

    out = []
    for row in packet['rows']:
        docs = row['docs']
        geometry = row['alignment']
        work = {}
        for arm in ARMS:
            edited = docs if arm=='direct' else [with_marks(d,s) for d,s in zip(docs,geometry[arm])]
            work[arm] = [infer(lambda:prompts(q,edited)) for q in row['claims']]
        baseline = []
        for q in row['claims']:
            qt = tags(q)
            a,b = (sum(w for x,w in qt.items() if x in tags(d)) for d in docs)
            baseline.append({'lexical':lexical(q,docs),'calendar':a-b})
        out.append({'case_id':row['case_id'],'page':row['page'],'doc_digests':[digest(d) for d in docs],
                    'claim_digests':[digest(q) for q in row['claims']],'alignment':geometry,'inference':work,'baselines':baseline})
        if len(out) % 16 == 0:
            print('Natural revision cases scored',len(out),'/',len(packet['rows']),flush=True)
    return {k:v for k,v in packet.items() if k!='rows'} | {'predictions_sha256':digest(out),'rows':out,'hardware':hardware,
            'model':args.model.name,'load_seconds':load_time}


def summarize(rows):
    if not rows:
        return {'n':0}
    n = len(rows)
    measures, paired = {}, {}
    for arm in (*ARMS,'lexical','calendar'):
        cells = np.asarray([[(1-2*i) * (r['inference'][arm][j]['mean'] if arm in ARMS else r['baselines'][j][arm])
                              for j,i in enumerate(r['correct'])] for r in rows])
        evidence = cells > 1.e-12
        ties = np.abs(cells) <= 1.e-12
        paired[arm] = evidence.all(axis=1).astype(int)
        measures[arm] = {'both':float(paired[arm].mean()),'both_count':int(paired[arm].sum()),
                         'accuracy':float((evidence+.5*ties).mean()),'ties':int(ties.sum()),
                         'forced_assignment':float((cells.sum(axis=1)>1.e-12).mean())}
        if arm in ARMS:
            measures[arm]['stable_correct'] = sum(all((1-2*i)*p>0 for p in r['inference'][arm][j]['margins'])
                                                  for r in rows for j,i in enumerate(r['correct']))/(2*n)
    index = np.random.default_rng(20261129).integers(n,size=(5000,n))
    effects = {}
    for arm in ('direct','placebo','lexical','calendar'):
        d = paired['diff']-paired[arm]
        effects[arm] = {'point':float(d.mean()),'ci95':np.quantile(d[index].mean(axis=1),[.025,.975]).tolist()}
    return {'n':n,'scores':measures,'diff_minus':effects}


def evaluate(args):
    s,t = read(args.scores),read(args.truth)
    if digest(s['rows'])!=s['predictions_sha256'] or digest(t['rows'])!=t['labels_sha256'] or s['input_sha256']!=t['input_sha256']:
        raise ValueError('Scores or labels changed after locking')
    bank = {r['case_id']:r for r in t['rows']}
    if len(bank)!=len(s['rows']) or bank.keys()!={r['case_id'] for r in s['rows']}:
        raise ValueError('External label population differs')
    rows = [r | bank[r['case_id']] for r in s['rows']]
    full = summarize(rows)
    by_group = {name:summarize([r for r in rows if filter_(r)]) for name,filter_ in (
        ('same_dates',lambda r:r['same_dates']),('different_dates',lambda r:not r['same_dates']),
        ('date_only_claim_change',lambda r:r['date_only_claim_change']),
        ('calendar_ties_on_both_claims',lambda r:all(not x['calendar'] for x in r['baselines'])),
        ('at_least_one_explicit_refutation',lambda r:'REFUTES' in r['alternative_label']),
        ('both_other_labels_insufficient',lambda r:'REFUTES' not in r['alternative_label']))}
    work = {}
    layout = {}
    for arm in ARMS:
        claims = [x for r in rows for x in r['inference'][arm]]
        nums = [x['work'] for x in claims]
        data = {k:mean(r[k] for r in nums) for k in ('inputs','forwards','tokens','seconds')}
        data['peak_mib'] = max(r['peak_mib'] for r in nums)
        data['questions_per_second'] = 1/data['seconds']
        data['gpu_hours_1000'] = data['seconds']/3.6
        work[arm] = data
        a,b,c,d = np.asarray([x['margins'] for x in claims]).T
        balanced = np.abs((a+b+c+d)/4)
        position = np.abs((a+b-c-d)/4)
        digit = np.abs((a-b-c+d)/4)
        layout[arm] = {'median_balanced_margin':float(np.median(balanced)),
                       'median_position_contrast':float(np.median(position)),
                       'median_option_number_contrast':float(np.median(digit)),
                       'position_larger_count':int((position>balanced).sum()),
                       'number_larger_count':int((digit>balanced).sum())}
    delta = full['diff_minus']
    passed = delta['placebo']['point'] >= .05 and all(delta[k]['ci95'][0] > 0 for k in ('direct','placebo'))
    print('Revision comparison',full,'gate',passed,flush=True)
    return s | {'rows':rows,'labels_sha256':t['labels_sha256'],'summary':full,'subgroups':by_group,
                'layout_effects':layout,'cost_per_claim':work,'passes':passed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='stage',required=True)
    a,b,c = (sub.add_parser(x) for x in ('prepare','score','evaluate'))
    a.add_argument('--max-cases',type=int,default=120,choices=range(30,121),metavar='30..120')
    for parser,fields in ((a,('development','test','truth')),(b,('prepared','model')),(c,('scores','truth'))):
        for k in (*fields,'output'):
            parser.add_argument('--'+k,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists() or (args.stage=='prepare' and args.truth.exists()):
        p.error('Use a fresh output path')
    write(args.output,{'prepare':prepare,'score':score,'evaluate':evaluate}[args.stage](args))


if __name__=='__main__':
    main()
