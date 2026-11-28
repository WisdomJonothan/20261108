"""Test whether balanced document pairs expose evidence complementarity."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from math import log2, sqrt
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from benchmark_pairwise_replacement_v2 import passages, terms
from eval_event_date_windows import write_gz
from coverage_cf_bound import read_steps
from replay_anchor_cap import z
from replay_contrastive_evidence_admission import read
from replay_question_contrast_head import digest, input_sets


DEPTH = 10
HEAD = 4
EXCERPT_WORDS = 96
SAMPLE_PER_STRATUM = 48
ARMS = ('base', 'pointwise', 'mmr', 'anchor_pair', 'balanced')


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return list(map(json.loads, stream))


def news_key(url):
    return 'news-' + digest(url)[:24]


def paragraph_key(p):
    return 'wiki-' + digest([p['title'], p['paragraph_text']])[:24]


def sample(rows, count):
    groups = defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    return [r for g in sorted(groups) for r in
            sorted(groups[g], key=lambda x: digest(['pair-evidence-v1', x['qid']]))[:count]]


def external(root, dataset, count=SAMPLE_PER_STRATUM):
    if dataset == 'multihop_news':
        corpus = {news_key(r['url']): f"{r['title']}\n{r['source']}, published {r['published_at'][:10]}\n{r['body']}"
                  for r in load(root / 'news-corpus.json')}
        rows = [{'qid': str(i), 'group': r['question_type'], 'query': r['query']}
                for i,r in enumerate(load(root / 'news-queries.json')) if r['question_type'] != 'null_query']
    else:
        source = jsonl(root / 'musique-dev.jsonl')
        corpus = {paragraph_key(p): p['title']+'\n'+p['paragraph_text']
                  for r in source for p in r['paragraphs']}
        rows = [{'qid': r['id'], 'group': f"{len(r['question_decomposition'])}-hop", 'query': r['question']}
                for r in source if r['answerable']]
    return corpus, sample(rows, count)


class BM25:
    def __init__(self, texts):
        self.vectorizer = CountVectorizer(token_pattern=r'(?u)\b\w+\b', dtype=np.float64)
        matrix = self.vectorizer.fit_transform(texts)
        lens = np.asarray(matrix.sum(axis=1)).ravel()
        df = np.bincount(matrix.indices, minlength=matrix.shape[1])
        idf = np.log1p((len(texts)-df+0.5)/(df+0.5))
        # Each CSR entry belongs to the corresponding document's length row.
        normalizer = np.repeat(1.2 * (0.25 + .75*lens/lens.mean()), np.diff(matrix.indptr))
        matrix.data = idf[matrix.indices] * (matrix.data * 2.2) / (matrix.data + normalizer)
        self.weights = matrix

    def top(self, text):
        query = self.vectorizer.transform([text])
        query.data.fill(1.0)
        scores = (self.weights @ query.T).toarray().ravel()
        return np.argsort(-scores, kind='stable')[:DEPTH].tolist()


def prepare(args):
    output = {}
    for dataset in ('multihop_news','musique'):
        begun = perf_counter()
        corpus, rows = external(args.external, dataset)
        ids = sorted(corpus)
        retrieval = BM25([corpus[d] for d in ids])
        ready = perf_counter()
        prepared = []
        for r in rows:
            before = perf_counter()
            ranking = [ids[i] for i in retrieval.top(r['query'])]
            query_terms = terms(r['query'])
            texts = [passages(corpus[d], query_terms, win=EXCERPT_WORDS, stride=64)[0]
                     for d in ranking[:HEAD]]
            elapsed = perf_counter() - before
            prepared.append(r | {'ranking': ranking, 'texts': texts, 'candidate_seconds': elapsed})
        output[dataset] = {'corpus_documents':len(ids), 'setup_seconds':ready-begun, 'queries':prepared}
    start = perf_counter()
    prior = input_sets(args.reteco_inputs)
    rows = sample([r | {'group':r['domain']} for r in prior], 8)
    ret = []
    for r in rows:
        before = perf_counter()
        ranking = r['current']
        excerpts = dict(zip(r['docs'],r['excerpts'],strict=True))
        words = terms(r['query'])
        texts = [passages(excerpts[d], words, win=EXCERPT_WORDS, stride=64)[0] for d in ranking[:HEAD]]
        ret.append({k:r[k] for k in ('qid','query','group')} |
                   {'ranking':ranking,'texts':texts,'candidate_seconds':perf_counter()-before})
    output['reteco_train'] = {'setup_seconds':perf_counter()-start, 'queries':ret}
    for name, section in output.items():
        print(name,len(section['queries']), section.get('corpus_documents','fixed list'), flush=True)
    return {'datasets':output, 'input_hash':digest(output)}


class QwenScorer:
    def __init__(self, path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from run_qwen3_rerank import PREFIX, SUFFIX

        self.torch = torch
        torch.set_num_threads(3)
        start = perf_counter()
        self.token = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
        self.prefix = self.token.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.token.encode(SUFFIX, add_special_tokens=False)
        targets = [self.token.encode(raw,add_special_tokens=False) for raw in ('no','yes')]
        if any(len(ids)!=1 for ids in targets) or targets[0]==targets[1]:
            raise ValueError('Expected two distinct single-token decisions')
        self.no,self.yes = [ids[0] for ids in targets]
        torch.cuda.synchronize()
        self.load_seconds = perf_counter()-start

    def score(self, query, docs):
        from run_qwen3_rerank import INSTRUCT

        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        prompts = [f'<Instruct>: {INSTRUCT}\n<Query>: {query}\n<Document>: {doc}' for doc in docs]
        budget = 512 - len(self.prefix) - len(self.suffix)
        bodies = self.token(prompts, add_special_tokens=False)['input_ids']
        if any(len(body)>budget for body in bodies):
            raise ValueError('Prompt exceeds the measured common token budget')
        ids = [self.prefix+body+self.suffix for body in bodies]
        batch = self.token.pad({'input_ids':ids},padding=True,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            logits = self.model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
            values = (logits[:, self.yes]-logits[:, self.no]).tolist()
        torch.cuda.synchronize()
        if not np.isfinite(values).all():
            raise ValueError('Non-finite reranking scores')
        return values, {'prompts':len(ids), 'forward_batches':1, 'prompt_tokens':sum(map(len,ids)),
                        'padded_tokens':batch['input_ids'].numel(), 'seconds':perf_counter()-start,
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                        'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}

    def recode(self, query, texts):
        def cap(text, limit):
            ids = self.token.encode(text,add_special_tokens=False,truncation=True,max_length=limit)
            return self.token.decode(ids,skip_special_tokens=True)
        return cap(query,136), [cap(text,128) for text in texts]


def pair_passages(scorer, query, texts, pairs):
    prompts = [f'[Passage 1]\n{texts[i]}\n[Passage 2]\n{texts[j]}'
               for pair in pairs for i,j in (pair, pair[::-1])]
    scores,cost = scorer.score(query,prompts)
    return {tuple(sorted(pair)):(scores[2*i]+scores[2*i+1])/2
            for i,pair in enumerate(pairs)}, scores,cost


def decisions(first, pairs, similarity):
    candidates = sorted(range(HEAD), key=lambda i: (-first[i], i))
    anchor, *rest = candidates
    point = z([first[i] for i in rest])
    direct, balance = [], []
    for i in rest:
        b,c = [j for j in rest if j!=i]
        score = pairs[tuple(sorted((anchor,i)))]
        direct.append(score)
        balance.append(score+pairs[tuple(sorted((b,c)))])
    values = {'pointwise':point, 'mmr':point-z(similarity), 'anchor_pair':point+z(direct),
              'balanced':point+z(balance)}
    order = {}
    for arm, signal in values.items():
        # Treat floating-point roundoff as a tie and keep the pointwise order.
        winner = rest[int(np.argmax(np.round(signal, 12)))]
        # A single swap leaves prefix-4 membership and ranks 5-10 invariant.
        rank = candidates.copy()
        index = rank.index(winner)
        rank[1],rank[index] = rank[index],rank[1]
        order[arm] = rank
    return order


def score_query(scorer, row):
    query, texts = scorer.recode(row['query'],row['texts'])
    texts_to_score = [f'[Passage 1]\n{t}' for t in texts]
    point, solo = scorer.score(query,texts_to_score)
    anchor = max(range(HEAD), key=lambda i: (point[i],-i))
    rest = sorted((i for i in range(HEAD) if i!=anchor),key=lambda i:(-point[i],i))
    with_anchor = [(anchor,i) for i in rest]
    without_anchor = list(combinations(rest,2))
    joint,p1,c1 = pair_passages(scorer,query,texts,with_anchor)
    leftover,p2,c2 = pair_passages(scorer,query,texts,without_anchor)
    terms_by_doc = [terms(t) for t in texts]
    given = terms_by_doc[anchor]
    sims = [len(given & terms_by_doc[i])/max(1,sqrt(len(given)*len(terms_by_doc[i]))) for i in rest]
    ranks = decisions(point,joint|leftover,sims)
    original = row['ranking']
    order = {'base':original} | {a:[original[i] for i in ind]+original[HEAD:] for a,ind in ranks.items()}
    return {name: row[name] for name in ('qid','group','candidate_seconds')} | {
        'rankings':order, 'pointwise_scores':point, 'anchor_pairs':with_anchor,
        'other_pairs':without_anchor, 'anchor_pair_logits':p1, 'other_pair_logits':p2,
        'similarity':sims,'cost':{'single':solo,'anchor':c1,'other':c2}}


def infer(args):
    packet = read(args.inputs)
    datasets = packet['datasets']
    if packet['input_hash']!=digest(datasets) or args.dataset not in datasets:
        raise ValueError('Input manifest changed')
    scorer = QwenScorer(args.model)
    scorer.score('Which passage reports the event?', ['An archive was opened.']*6)
    section = datasets[args.dataset]
    rows = []
    for row in section['queries']:
        rows.append(score_query(scorer,row))
        if len(rows)%32==0:
            print(args.dataset, len(rows), '/',len(section['queries']),flush=True)
    rank_hash = digest([[r['qid'],r['rankings']] for r in rows])
    print(args.dataset,len(rows),'ranking_sha256',rank_hash,flush=True)
    return {'dataset':args.dataset, 'input_hash':packet['input_hash'],'rank_hash':rank_hash,
            'population':{k:v for k,v in section.items() if k!='queries'},
            'hardware':scorer.torch.cuda.get_device_name(),'model':args.model.name,
            'weight_load_seconds':scorer.load_seconds,'per_query':rows}


def stabilize_rank_ties(source):
    rows = source['per_query']
    previously = source['rank_hash']
    changed = 0
    for r in rows:
        pairs = r['anchor_pairs'] + r['other_pairs']
        logits = r['anchor_pair_logits'] + r['other_pair_logits']
        sym = {tuple(sorted(pair)):mean(logits[2*i:2*i+2]) for i,pair in enumerate(pairs)}
        fixed = r['rankings']['base']
        template = decisions(r['pointwise_scores'], sym, r['similarity'])
        order = {'base':fixed} | {arm:[fixed[i] for i in indices]+fixed[HEAD:]
                                 for arm,indices in template.items()}
        changed += order != r['rankings']
        r['rankings'] = order
    return source | {'rank_hash':digest([[r['qid'],r['rankings']] for r in rows]),
                     'original_rank_hash':previously, 'roundoff_ties_resolved':changed}


def qrels(root, reteco, dataset, rows):
    if dataset == 'multihop_news':
        data = load(root / 'news-queries.json')
        return {r['qid']: {news_key(e['url']) for e in data[int(r['qid'])]['evidence_list']} for r in rows}
    if dataset == 'musique':
        data = {r['id']: r for r in jsonl(root / 'musique-dev.jsonl')}
        return {r['qid']: {paragraph_key(p) for p in data[r['qid']]['paragraphs'] if p['is_supporting']}
                for r in rows}
    required = {(r['group'], r['qid']) for r in rows}
    refs = defaultdict(set)
    for d in {group for group, _ in required}:
        with (reteco / d / 'qrels_train.txt').open(encoding='utf-8') as stream:
            for line in stream:
                q, _, doc, value = line.split()
                if int(value)>0 and (d,q) in required:
                    refs[d,q].add(doc)
    return {r['qid']:refs[r['group'],r['qid']] for r in rows}


def metric(order, gold):
    idcg = sum(1/log2(i+2) for i in range(min(DEPTH,len(gold))))
    dcg = sum(1/log2(i+2) for i, doc in enumerate(order[:DEPTH]) if doc in gold)
    return {'ndcg10':dcg/idcg, 'recall2':len(set(order[:2])&gold)/len(gold),
            'recall3':len(set(order[:3])&gold)/len(gold), 'complete2':float(gold <= set(order[:2]))}


def paired_effect(groups, metric_name, reference):
    rng = np.random.default_rng(20261129)
    deltas = {g:np.array([r['metrics']['balanced'][metric_name]-r['metrics'][reference][metric_name]
                          for r in rows]) for g,rows in groups.items()}
    draws = [x[rng.integers(len(x),size=(4000,len(x)))].mean(axis=1) for x in deltas.values()]
    means = {group:float(x.mean()) for group,x in deltas.items()}
    return {'delta': mean(means.values()), 'ci95':np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist(),
            'groups':means}


def costs(rows):
    stages = {'pointwise':('single',), 'mmr':('single',), 'anchor_pair':('single','anchor'),
              'balanced':('single','anchor','other')}
    profile = {}
    for arm, wanted in stages.items():
        entries = [r['cost'][stage] for r in rows for stage in wanted]
        totals = {name:sum(e[name] for e in entries) for name in
                  ('prompts','forward_batches','prompt_tokens','padded_tokens','seconds')}
        n, seconds = len(rows),totals['seconds']
        gpu_hours = seconds/n*1000/3600
        profile[arm] = {'total':totals, 'prompts_per_query':totals['prompts']/n,
                        'batches_per_query':totals['forward_batches']/n,
                        'prompt_tokens_per_query':totals['prompt_tokens']/n,
                        'mean_seconds_per_query':seconds/n, 'queries_per_second':n/seconds,
                        'prompt_tokens_per_second':totals['prompt_tokens']/seconds,
                        'padded_tokens_per_second':totals['padded_tokens']/seconds,
                        'allocated_peak_mib':max(e['peak_allocated_mib'] for e in entries),
                        'reserved_peak_mib':max(e['peak_reserved_mib'] for e in entries),
                        'gpu_hours_per_1000_queries':gpu_hours, 'usd_per_1000_at_one_usd_per_hour':gpu_hours,
                        'api_usd_per_1000_queries':0}
    return profile


def grade(args):
    source, packet = read(args.raw),read(args.inputs)
    name = source['dataset']
    prepared = packet['datasets'][name]['queries']
    rows = source['per_query']
    if (source['rank_hash']!=digest([[r['qid'],r['rankings']] for r in rows])
            or source['input_hash'] != packet['input_hash']
            or [r['qid'] for r in rows]!=[r['qid'] for r in prepared]):
        raise ValueError('Frozen population or ranking changed')
    for r,p in zip(rows,prepared,strict=True):
        frozen = p['ranking']
        if r['group'] != p['group'] or r['rankings']['base'] != frozen:
            raise ValueError('Candidate reference changed')
        for order in r['rankings'].values():
            if set(order[:HEAD])!=set(frozen[:HEAD]) or order[HEAD:]!=frozen[HEAD:]:
                raise ValueError('Reranking exceeded the declared action space')
    source = stabilize_rank_ties(source)
    gold = qrels(args.external,args.reteco,name,rows)
    if not all(gold.values()):
        raise ValueError('Every evaluated query requires released relevance judgments')
    steps = {}
    if name == 'reteco_train':
        steps = {g:read_steps(args.reteco / g / 'qrels_steps_train.txt') for g in {r['group'] for r in rows}}
    groups = defaultdict(list)
    for r in rows:
        target = gold[r['qid']]
        r['metrics'] = {a:metric(o,target) for a,o in r['rankings'].items()}
        fixed = r['rankings']['pointwise']
        first = fixed[0] in target
        r['rank2_opportunity'] = not (fixed[1] in target) and bool(set(fixed[2:4])&target)
        r['anchor_judged_positive'] = first
        r['max_recall2_at_fixed_anchor'] = (int(first)+int(bool(set(fixed[1:HEAD])&target)))/len(target)
        if steps:
            available = steps[r['group']].get(r['qid'],{})
            if available:
                r['step_coverage3'] = {a:sum(not hits.isdisjoint(o[:3]) for hits in available.values())/len(available)
                                       for a,o in r['rankings'].items()}
        groups[r['group']].append(r)
    measures = ('ndcg10','recall2','recall3','complete2')
    scores = {g:{a:{m:mean(r['metrics'][a][m] for r in rs) for m in measures}
                 for a in ARMS} for g,rs in groups.items()}
    macro = {a:{m:mean(g[a][m] for g in scores.values()) for m in measures} for a in ARMS}
    pair = {a:{m:paired_effect(groups,m,a) for m in ('ndcg10','recall2','recall3')}
            for a in ('pointwise','mmr','anchor_pair')}
    gate = all(v[m]['delta']>0 for v in pair.values() for m in ('ndcg10','recall2'))
    profile = costs(rows)
    result = source | {'macro':macro, 'group_scores':scores, 'contrasts':pair, 'advance':gate,
                       'cost_profile':profile, 'topics':len(rows),
                       'mean_candidate_seconds':mean(r['candidate_seconds'] for r in rows),
                       'max_recall2_at_fixed_anchor':mean(mean(r['max_recall2_at_fixed_anchor'] for r in g)
                                                          for g in groups.values()),
                       'possible_positive_rank2_edits':sum(r['rank2_opportunity'] for r in rows)}
    if steps:
        annotated = [r for r in rows if 'step_coverage3' in r]
        result['annotated_topics'] = len(annotated)
        result['step_coverage3_query_mean'] = {a:mean(r['step_coverage3'][a] for r in annotated) for a in ARMS}
    print(name, json.dumps({'scores':macro,'advance':gate,'cost':profile},indent=2),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage',required=True)
    prep = stages.add_parser('prepare')
    prep.add_argument('--external',type=Path,required=True)
    prep.add_argument('--reteco-inputs',type=Path,nargs=3,required=True)
    score = stages.add_parser('infer')
    score.add_argument('--inputs',type=Path,required=True)
    score.add_argument('--model',type=Path,required=True)
    score.add_argument('--dataset',choices=('multihop_news','musique','reteco_train'),required=True)
    eval_stage = stages.add_parser('evaluate')
    for arg in ('raw','inputs','external','reteco'):
        eval_stage.add_argument(f'--{arg}',type=Path,required=True)
    for stage in (prep,score,eval_stage):
        stage.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path.')
    action = {'prepare':prepare,'infer':infer,'evaluate':grade}[args.stage]
    write_gz(args.output,action(args))


if __name__=='__main__':
    main()
