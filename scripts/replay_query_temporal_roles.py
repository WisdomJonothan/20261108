"""Classify a query's marked time phrase and audit its downstream use in RETECO."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from coverage_cf_bound import ndcg10, read_qrels
from replay_temporal_binding import digest, paired, read, write


ROLES = ('scope', 'premise', 'background', 'ambiguous')
DESCRIPTIONS = {
    'scope': 'The phrase limits the period about which the requested event, statement, or state must be answered. '
             'It can specify one of several comparison periods.',
    'premise': 'The date is a claim, guess, or hypothetical premise the user allows the answer to verify, '
               'correct, or reason about. Evidence giving another date could directly answer.',
    'background': 'The date describes background, a quoted title, an illustration, or a separate event. '
                  'It does not constrain the main requested answer.',
    'ambiguous': 'The marked phrase is incomplete, has multiple readings, or cannot be interpreted as a well-formed time scope.',
}


def key(r):
    return r['domain'], r['qid']


def score(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    packet = read(args.prepared)
    bank = {key(r):r['query'] for path in args.inputs for r in read(path)['per_query']}
    rows = [r for r in packet['rows'] if 'scope' in r]
    torch.set_num_threads(2)
    loaded = perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                               dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    load_seconds = perf_counter() - loaded
    labels = [tok.encode(str(i), add_special_tokens=False) for i in range(4)]
    if any(len(x)!=1 for x in labels) or len({x[0] for x in labels})!=4:
        raise ValueError('Expected four distinct single-token labels')
    ids = [x[0] for x in labels]
    predictions = []
    for row in rows:
        original = bank[key(row)]
        marked = row['focus'].replace(row['expression'], '['+row['expression']+']', 1)
        orders = [ROLES[i:]+ROLES[:i] for i in range(len(ROLES))]
        texts = []
        for order in orders:
            options = '\n'.join(f'{i}. {DESCRIPTIONS[r]}' for i,r in enumerate(order))
            instruction = ('Classify the role of the bracketed time phrase in this retrieval question. '
                           'Use the full question to distinguish the actual request from an example. '
                           'Return just the most appropriate option number.\n'+options+
                           '\n\nFull question\n'+original+'\n\nMarked excerpt from that question\n'+marked)
            texts.append(tok.apply_chat_template([{'role':'user','content':instruction}],
                                                  tokenize=False, add_generation_prompt=True) + 'Decision: ')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        x = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt')
        lengths = x['attention_mask'].sum(-1).tolist()
        if max(lengths) > 3072:
            raise ValueError(f'Overlong role audit input {key(row)}')
        with torch.inference_mode():
            logits = model(**x.to('cuda'), use_cache=False, logits_to_keep=1).logits[:, -1, ids].float().cpu().numpy()
        torch.cuda.synchronize()
        aligned = [[float(v[order.index(role)]) for role in ROLES] for order,v in zip(orders, logits)]
        votes = [ROLES[int(np.argmax(v))] for v in aligned]
        predictions.append({k:row[k] for k in ('domain','qid')} |
                           {'logits':aligned, 'votes':votes,
                            'predicted':ROLES[int(np.argmax(np.mean(aligned,axis=0)))],
                            'pass_scope':all(v=='scope' for v in votes),
                            'input_tokens':sum(lengths), 'forwards':1, 'seconds':perf_counter()-start,
                            'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20})
    return {'fingerprint':packet['fingerprint'], 'checkpoint':args.model.name,
            'gpu':torch.cuda.get_device_name(), 'load_seconds':load_seconds, 'rows':predictions}


def headroom(orders, labels):
    order = orders['current']
    scores = []
    for i in range(4):
        swapped = order.copy()
        swapped[0],swapped[i] = swapped[i],swapped[0]
        scores.append(ndcg10(swapped,labels))
    return max(scores)-scores[0]


def evaluate(args):
    paper, predictions = read(args.prepared), read(args.roles)
    reviewed = json.loads(args.review.read_text(encoding='utf-8'))
    manifests = [read(path) for path in args.ranks]
    signature = paper['fingerprint']
    if not all(x==signature for x in (predictions['fingerprint'], reviewed['fingerprint'],
                                      *(r['model_pass']['fingerprint'] for r in manifests))):
        raise ValueError('Role and ranking inputs changed')
    labels = {key(r):r['role'] for r in reviewed['roles']}
    predicted = {key(r):r for r in predictions['rows']}
    if labels.keys() != predicted.keys():
        raise ValueError('Mismatched roles and reviewed question IDs')
    confusion = {r:dict(Counter(predicted[k]['predicted'] for k in labels if labels[k]==r)) for r in ROLES}
    gold = {d: read_qrels(args.data/d/'qrels_train.txt') for d in sorted({r['domain'] for r in paper['rows']})}
    results = {}
    for manifest in manifests:
        rows = manifest['per_query']
        probe_rows = {key(r):r for r in manifest['model_pass']['rows']}
        group = defaultdict(list)
        disposition = defaultdict(list)
        for r in rows:
            k = key(r)
            role = labels.get(k,'outside_parser')
            group[role].append(r)
            before = r['rankings']['direct']
            proposed = r['rankings']['conditional']
            if k in probe_rows:
                for e in probe_rows[k]['probes']:
                    doc = r['rankings']['current'][e['position']]
                    rel = doc in gold[k[0]][k[1]]
                    disposition[role].append({'qid':k[1], 'domain':k[0], 'doc':doc,
                                              'outside':e['expected']<0, 'qrel_positive':rel,
                                              'event_year':e['target'][-1]})
            gates = {'model_scope':predicted[k]['pass_scope'] if k in predicted else False,
                     'reviewed_scope':role=='scope'}
            for arm, approve in gates.items():
                r['rankings'][arm] = proposed if approve else before
                r['ndcg'][arm] = ndcg10(r['rankings'][arm],gold[k[0]][k[1]])
            r['headroom'] = headroom(r['rankings'], gold[k[0]][k[1]])
        compiled = {}
        for label, batch in [('all',rows),('active',[r for r in rows if r['active']]), *sorted(group.items())]:
            compiled[label] = {'queries':len(batch), 'active':sum(r['active'] for r in batch),
                               'possible_head_gain_queries':sum(r['headroom']>1e-12 for r in batch),
                               'positive_headroom_sum':sum(r['headroom'] for r in batch),
                               'effects': {f'{a}_minus_{b}':paired(batch, a, b) for a,b in
                                           (('model_scope','conditional'),('model_scope','current'),
                                            ('reviewed_scope','conditional'),('reviewed_scope','current'))}}
        domains = sorted(gold)
        ceiling = {}
        for name, eligible in (('any_head', lambda r: True), ('parser', lambda r: key(r) in labels),
                               ('edit_available',lambda r: r['active']),
                               ('reviewed_scope_and_edit',lambda r: r['active'] and labels[key(r)]=='scope')):
            ceiling[name] = mean(mean(r['headroom'] if eligible(r) else 0.
                                      for r in rows if r['domain']==d) for d in domains)
        results[manifest['model_pass']['kind']] = {'summary':compiled, 'role_document_audit':disposition,
                                                   'all_query_oracle_headroom':ceiling}
    n = len(predicted)
    totals = {name:sum(r[name] for r in predicted.values()) for name in ('input_tokens','forwards','seconds')}
    totals['prompts'] = n*len(ROLES)
    return {'reviewed_questions':n, 'confusion':confusion,
            'classification_accuracy':sum(predicted[k]['predicted']==v for k,v in labels.items())/n,
            'balanced_recall':mean(confusion[r].get(r,0)/sum(confusion[r].values()) for r in ROLES),
            'scope_agreement':dict(Counter(labels[k] for k,v in predicted.items() if v['pass_scope'])),
            'timed_totals':totals,'peak_allocated_mib':max(r['peak_allocated_mib'] for r in predicted.values()),
            'ranking_checks':results,'role_predictions':predictions}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='stage', required=True)
    s = modes.add_parser('score')
    s.add_argument('--model',type=Path,required=True)
    s.add_argument('--inputs',type=Path,nargs=3,required=True)
    e = modes.add_parser('evaluate')
    e.add_argument('--ranks',type=Path,nargs=2,required=True)
    for name in ('data','review','roles'):
        e.add_argument(f'--{name}',type=Path,required=True)
    for p in (s,e):
        p.add_argument('--prepared',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    result = score(args) if args.stage=='score' else evaluate(args)
    write(args.output, result)
    if args.stage=='score':
        print('role logits',len(result['rows']),'queries',flush=True)
    else:
        print('accuracy',result['classification_accuracy'],'scope agreement',result['scope_agreement'],flush=True)


if __name__=='__main__':
    main()
