"""Retrieve from the official corpus using only the query side of temporal guidance."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_swap_step_coverage import coverage
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import DOMAINS, read_steps
from ir_metrics import ndcg_at_k
from lib_reteco import load_examples, read_trec_run
from official.scorer import load_qrels
from run_decomposed_retrieval import clean, INSTRUCTION


PROTECTED = 80
POOL = 100
SEARCH_DEPTH = 200
ARMS = ('original','flat_guidance','action_rrf','action_interleaved','uncovered_action')


def load_query_guidance(path):
    """Retain only the text fields released verbatim on the query side at test time."""
    result = {}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            query = record['query_guidance']
            actions = list(dict.fromkeys(clean(step['action']) for step in query['retrieval_plan'] if step.get('action')))
            constraints = list(dict.fromkeys(clean(v) for field in ('key_time_anchors','query_temporal_signals') for v in query[field] if v))
            if record['id'] in result:
                raise ValueError(f'Duplicate query guidance ID in {path.name}')
            result[record['id']] = ([a for a in actions if a],[c for c in constraints if c])
    return result


def query_views(question, guidance):
    actions, constraints = guidance
    time = 'Time cues: '+', '.join(constraints) if constraints else ''
    base = question
    if not actions:
        return [base,base,base]
    flat = ' '.join(x for x in (' '.join(actions),time,'Question: '+base) if x)
    isolated = [' '.join(x for x in (action,time,'Question: '+base) if x) for action in actions]
    return [base,flat,*isolated]


def candidate_pools(views):
    base,flat,*actions = views
    fixed = base[:PROTECTED]
    chosen = set(fixed)
    vote = [{doc:1/(61+i) for i,doc in enumerate(order)} for order in actions]
    summed = Counter()
    for ballot in vote:
        summed.update(ballot)
    rrf = sorted(summed,key=lambda doc:(-summed[doc],doc))

    def add(order):
        used = chosen.copy()
        tail = []
        for doc in order:
            if doc not in used:
                used.add(doc)
                tail.append(doc)
                if len(tail) == POOL-PROTECTED:
                    return [*fixed,*tail]
        raise ValueError('A guidance view has insufficient unseen candidates')

    def uncovered():
        mass = [sum(ballot.get(doc,0.) for doc in fixed) for ballot in vote]
        allocated = chosen.copy()
        cursors = [iter(order) for order in actions]
        for _ in range(POOL-PROTECTED):
            index = min(range(len(actions)),key=mass.__getitem__)
            doc = next(d for d in cursors[index] if d not in allocated)
            allocated.add(doc)
            for j,ballot in enumerate(vote):
                mass[j] += ballot.get(doc,0.)
            yield doc

    result = {'original':base[:POOL],'flat_guidance':add(flat),'action_rrf':add(rrf),
              'action_interleaved':add(doc for pair in zip(*actions,strict=True) for doc in pair),
              'uncovered_action':add(uncovered())}
    if any(len(set(docs)) != POOL or docs[:PROTECTED] != fixed for docs in result.values()):
        raise ValueError('Protected prefix and candidate budget must match')
    return result


def encode(texts, model, tokenizer, device, *, token_inputs=False):
    import torch

    batches, tokens, padded, clipped, embeddings = 0,0,0,0,[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for i in range(0,len(texts),32):
        batch = texts[i:i+32]
        if token_inputs:
            inputs = tokenizer.pad({'input_ids': batch}, padding=True, return_tensors='pt')
        else:
            inputs = tokenizer([INSTRUCTION+t for t in batch],padding=True,truncation=True,
                               max_length=512,return_tensors='pt')
        mask = inputs['attention_mask']
        lengths = mask.sum(1)
        tokens += int(lengths.sum())
        padded += mask.numel()
        clipped += int((lengths==512).sum())
        with torch.inference_mode():
            cls = model(**inputs.to(device)).last_hidden_state[:,0].float()
            embeddings.append(torch.nn.functional.normalize(cls,dim=-1))
        batches += 1
    result = torch.cat(embeddings)
    torch.cuda.synchronize()
    return result,dict(model_calls=len(texts),batches=batches,tokens=tokens,padded_tokens=padded,at_cap=clipped,
                       seconds=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def search(vectors,matrix,ids):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    docs = torch.from_numpy(matrix).to(vectors.device)
    rankings = []
    for start_row in range(0,len(vectors),32):
        scores = vectors[start_row:start_row+32]@docs.T
        values, found = torch.topk(scores,SEARCH_DEPTH+1,dim=-1,sorted=True)
        for i,(value,index) in enumerate(zip(values.tolist(),found.tolist(),strict=True)):
            if value[-1] == value[-2]:
                index = torch.argsort(scores[i],descending=True,stable=True)[:SEARCH_DEPTH].tolist()
            else:
                index = [j for _,j in sorted(zip(value[:SEARCH_DEPTH],index[:SEARCH_DEPTH],strict=True),key=lambda pair:(-pair[0],pair[1]))]
            rankings.append([ids[k] for k in index])
    torch.cuda.synchronize()
    return rankings,dict(seconds=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def predict(args):
    import torch
    from transformers import AutoModel,AutoTokenizer

    run_start = perf_counter()
    torch.set_num_threads(4)
    model_path = args.root/'models/bge-base-en-v1.5'
    tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    device = torch.device('cuda')
    model = AutoModel.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16).to(device).eval()
    output, sources, costs = [], {}, {}
    for domain in DOMAINS:
        base = args.root/'data/track1_tempo'/domain
        guide_path, topic_path, doc_path = (base/name for name in ('guidance_train.jsonl','examples_train.jsonl','documents.jsonl'))
        queries, texts = load_examples(base,'train')
        guides = load_query_guidance(guide_path)
        if len(set(queries)) != len(queries) or guides.keys()!=set(queries):
            raise ValueError('TRAIN topics and the query guidance differ')
        with doc_path.open(encoding='utf8') as stream:
            ids = [json.loads(line)['id'] for line in stream if line.strip()]
        embedding_path = args.root/'emb'/f'doc_emb_bge-base-en-v1.5_{len(ids)}.npy'
        matrix = np.load(embedding_path)
        if matrix.shape!=(len(ids),model.config.hidden_size) or matrix.dtype !=np.float32 or len(set(ids))!=len(ids):
            raise ValueError('The official corpus and archived BGE index differ')
        archived_path = args.root/'runs/cross_pool_bge_20261125'/f'dense_bge_{domain}_train.trec'
        archived = read_trec_run(archived_path)
        if archived.keys()!=guides.keys():
            raise ValueError('The archived original-query rankings have different topics')
        views = [query_views(text,guides[q]) for q,text in zip(queries,texts,strict=True)]
        vectors, encoding = encode([view for row in views for view in row],model,tokenizer,device)
        by_view, timing = search(vectors,matrix,ids)
        del vectors,matrix
        start = 0
        overlap = []
        for q,view in zip(queries,views,strict=True):
            finish = start+len(view)
            pools = candidate_pools(by_view[start:finish])
            old = {d for _,_,d in archived[q][:POOL]}
            overlap.append(len(old & set(pools['original']))/POOL)
            output.append(dict(domain=domain,qid=q,pools=pools,actions=len(view)-2,missing_actions=not guides[q][0]))
            start = finish
        if start != len(by_view):
            raise ValueError('Every encoded view must supply one ranking')
        if mean(overlap)<.90:
            raise ValueError(f'Original-query retrieval does not reproduce the compatible index for {domain}')
        costs[domain] = dict(encoding=encoding,search=timing,queries=len(queries),archived_base_top100_overlap=mean(overlap))
        sources[domain] = {p.name:file_sha(p) for p in (guide_path,topic_path,doc_path,embedding_path,archived_path)}
        print(domain,len(output),encoding['model_calls'],encoding['seconds'],timing['seconds'],flush=True)
    if len(output)!=1211:
        raise ValueError('Expected all 1,211 official TRAIN topics')
    save(args.output,dict(rows=output,sources=sources,cost=costs,model_sha256=file_sha(model_path/'model.safetensors'),
                          wall_seconds=perf_counter()-run_start,external_api_calls=0,generated_tokens=0))


def evaluate_pools(args, arms, contrasts):
    frozen = load(args.predictions)
    rows = frozen['rows']
    if len({(r['domain'],r['qid']) for r in rows})!=1211:
        raise ValueError('Expected the entire frozen official training panel')
    paths = {d:(args.data_root/d/'qrels_train.txt',args.data_root/d/'qrels_steps_train.txt') for d in DOMAINS}
    labels = {d:load_qrels(p[0]) for d,p in paths.items()}
    steps = {d:read_steps(p[1]) for d,p in paths.items()}
    groups, cluster, report = defaultdict(list), [], []
    for r in rows:
        d,q = r['domain'],r['qid']
        gold = labels[d][q]
        units = steps[d].get(q,{})
        base = set(r['pools']['original'])
        original = set(r['pools']['original'][:PROTECTED])
        vals = {}
        for a, pool in r['pools'].items():
            candidates = set(pool)
            found = gold&candidates
            vals[a] = dict(recall=len(found)/len(gold) if gold else 0.,oracle=ndcg_at_k(sorted(found),gold),
                           new_positives=len((candidates-base)&gold),lost_positives=len((base-candidates)&gold),
                           outsider_steps=len(coverage(candidates,units)-coverage(original,units)),empty=not found)
        groups[d].append(len(report))
        report.append(dict(domain=d,qid=q,metrics=vals))
        cluster.append(dict(corpus_sha256=d,positive_ids=['family:'+q.rsplit('_',1)[0],*('doc:'+doc for doc in sorted(gold))]))
    summary = {a:{m:mean(mean(report[i]['metrics'][a][m] for i in v) for v in groups.values())
                  for m in report[0]['metrics'][a]} for a in arms}
    matrix = np.asarray([[sum(weight*r['metrics'][arm]['recall'] for arm, weight in contrast.items())
                          for contrast in contrasts.values()] for r in report])
    intervals = paired_intervals(cluster,[np.asarray(v) for v in groups.values()],matrix,list(groups),list(contrasts))
    return dict(summary=summary,paired_recall=intervals,rows=report,
                predictions_sha256=file_sha(args.predictions),cost=frozen['cost'],
                label_sha256={f'{d}/{p.name}':file_sha(p) for d,parts in paths.items() for p in parts})


def evaluate(args):
    comparisons = [(a,'original') for a in ARMS[1:]]+[('uncovered_action',a) for a in ARMS[1:-1]]
    contrasts = {f'{a}_vs_{b}':{a:1,b:-1} for a,b in comparisons}
    scored = evaluate_pools(args, ARMS, contrasts)
    summary, intervals = scored['summary'], scored['paired_recall']
    main = intervals['estimates']['uncovered_action_vs_original']
    advance = (main['point']>=.010 and main['shared_support_ci95'][0]>0
               and summary['uncovered_action']['recall']>max(summary[a]['recall'] for a in ARMS[1:-1]))
    save(args.output, scored | {'advance':advance})
    print(summary,main,advance,flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for name,flags in (('predict',('root',)),('score',('predictions','data-root'))):
        cmd = modes.add_parser(name)
        for flag in (*flags,'output'):
            cmd.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    (predict if args.mode=='predict' else evaluate)(args)


if __name__=='__main__':
    main()
