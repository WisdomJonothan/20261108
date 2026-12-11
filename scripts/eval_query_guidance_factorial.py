"""Isolate time cues, retrieval actions and representation order at fixed candidate depth."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import file_sha, load, save
from lib_reteco import load_examples
from retrieve_official_query_guidance import (INSTRUCTION, POOL, PROTECTED, encode, evaluate_pools,
                                              load_query_guidance, search)


ENCODED = ('matched_question', 'time_suffix', 'plan_suffix', 'both_suffix', 'both_prefix')
ARMS = ('original', 'existing_flat', *ENCODED)
CONTRASTS = {
    'time_with_plan': {'both_suffix': 1, 'plan_suffix': -1},
    'time_without_plan': {'time_suffix': 1, 'matched_question': -1},
    'plan_without_time': {'plan_suffix': 1, 'matched_question': -1},
    'interaction': {'both_suffix': 1, 'plan_suffix': -1, 'time_suffix': -1, 'matched_question': 1},
    'move_hints_to_front': {'both_prefix': 1, 'both_suffix': -1},
    'both_suffix_vs_original': {'both_suffix': 1, 'original': -1},
    'both_prefix_vs_existing_flat': {'both_prefix': 1, 'existing_flat': -1},
}


def controlled_inputs(tokenizer, instruction, question, actions, anchors):
    def tokenize(text, cap):
        return tokenizer(text, add_special_tokens=False, truncation=True, max_length=cap)['input_ids']

    q = tokenize('Question: ' + question, 256)
    t = tokenize(' Time cues: ' + ', '.join(anchors), 64) if anchors else []
    p = tokenize(' Retrieval plan: ' + ' '.join(actions), 176) if actions else []
    conditions = (q, q+t, q+p, q+p+t, p+t+q)
    result = [[tokenizer.cls_token_id, *instruction, *content, tokenizer.sep_token_id]
              for content in conditions]
    if max(map(len, result)) > 512:
        raise ValueError('Matched prompts exceed the encoder context')
    return result, (len(q), len(t), len(p))


def take_tail(base, additional):
    blocked = set(base[:PROTECTED])
    tail = [doc for doc in additional if doc not in blocked][:POOL-PROTECTED]
    pool = [*base[:PROTECTED], *tail]
    if len(set(pool)) != POOL:
        raise ValueError('Not enough distinct new candidate slots')
    return pool


def predict(args):
    import torch
    from transformers import AutoModel, AutoTokenizer

    start = perf_counter()
    torch.set_num_threads(4)
    archive = load(args.original)
    model_path = args.root/'models/bge-base-en-v1.5'
    if file_sha(model_path/'model.safetensors') != archive['model_sha256']:
        raise ValueError('BGE model differs from the archived retrieval run')
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    instruction = tokenizer(INSTRUCTION, add_special_tokens=False)['input_ids']
    device = torch.device('cuda')
    model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16).to(device).eval()
    rows = []
    cost = {}
    for domain, checks in archive['sources'].items():
        domain_rows = [r for r in archive['rows'] if r['domain'] == domain]
        corpus = args.root/'data/track1_tempo'/domain
        for name in ('documents.jsonl', 'guidance_train.jsonl', 'examples_train.jsonl'):
            if file_sha(corpus/name) != checks[name]:
                raise ValueError(f'Original source changed for {domain}/{name}')
        guidance = load_query_guidance(corpus/'guidance_train.jsonl')
        topics, questions = load_examples(corpus,'train')
        topic_text = dict(zip(topics, questions, strict=True))
        with (corpus/'documents.jsonl').open(encoding='utf-8') as source:
            documents = [json.loads(line)['id'] for line in source if line.strip()]
        embedding_path = args.root/'emb'/f'doc_emb_bge-base-en-v1.5_{len(documents)}.npy'
        if file_sha(embedding_path) != checks[embedding_path.name]:
            raise ValueError(f'Original corpus vectors changed for {domain}')
        index = np.load(embedding_path)
        controls = [controlled_inputs(tokenizer, instruction, topic_text[r['qid']], *guidance[r['qid']])
                    for r in domain_rows]
        inputs = [view for views, _ in controls for view in views]
        vectors, encoder_stats = encode(inputs, model, tokenizer, device, token_inputs=True)
        found, search_stats = search(vectors,index,documents)
        del index,vectors
        if len(found) != len(domain_rows)*len(ENCODED):
            raise ValueError('Search failed to return every input view')
        for i, (r, (_, token_counts)) in enumerate(zip(domain_rows, controls, strict=True)):
            start_view = i*len(ENCODED)
            views = dict(zip(ENCODED, found[start_view:start_view+len(ENCODED)], strict=True))
            pools = {'original': r['pools']['original'], 'existing_flat': r['pools']['flat_guidance']}
            pools.update({arm: take_tail(pools['original'], ranking) for arm,ranking in views.items()})
            union = set().union(*pools.values())
            source_ranks = {arm: {doc: rank for rank,doc in enumerate(ranking,1) if doc in union}
                            for arm,ranking in views.items()}
            rows.append(dict(domain=domain,qid=r['qid'],pools=pools,view_token_counts=token_counts,
                             source_ranks=source_ranks))
        cost[domain] = dict(queries=len(domain_rows), encoding=encoder_stats, search=search_stats)
        print(domain,len(rows),encoder_stats['model_calls'],flush=True)
    if len(rows) != 1211 or len(cost) != 13:
        raise ValueError('Expected the full official TRAIN panel')
    save(args.output,dict(rows=rows,cost=cost,original_sha256=file_sha(args.original),
                          wall_seconds=perf_counter()-start,paid_api_calls=0,generated_tokens=0))


def score(args):
    report = evaluate_pools(args, ARMS, CONTRASTS)
    main = report['paired_recall']['estimates']['time_with_plan']
    report['time_cue_gate'] = main['point']>=.005 and main['shared_support_ci95'][0]>0
    print(report['summary'], main, report['time_cue_gate'], flush=True)
    save(args.output,report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='mode',required=True)
    for action, fn, flags in (('predict',predict,('root','original')), ('score',score,('predictions','data-root'))):
        p = sub.add_parser(action)
        for flag in (*flags,'output'):
            p.add_argument('--'+flag,type=Path,required=True)
        p.set_defaults(run=fn)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    args.run(args)


if __name__=='__main__':
    main()
