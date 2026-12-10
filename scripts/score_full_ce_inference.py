"""Write the original full-question CE score stream used by maintained shortlist routing."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from build_maintained_shortlists import read_text
from lib_reteco import read_trec_run, write_trec_run
from score_anchor_inference import file_sha, write_checkpoint
from train_ce_fusion import clean_query, compose_query, split_raw_query, window_texts


QUERY_TOKENS = 256
WINDOW = 250
STRIDE = 192
PAIR_TOKENS = 508
BATCH = 4


def score_topics(topics, top, texts, tokenizer, model):
    ranked, calls, windows, input_tokens, padded_tokens = {}, 0, 0, 0, 0
    started = perf_counter()
    with torch.inference_mode():
        for index, topic in enumerate(topics, 1):
            qid = topic['id']
            title, body = split_raw_query(topic['query'])
            text = compose_query(clean_query(title), clean_query(body), 'full', 0)
            query_ids = tokenizer(text, add_special_tokens=False)['input_ids'][:QUERY_TOKENS]
            query = tokenizer.decode(query_ids)
            flat, spans = [], []
            for doc in top[qid]:
                start = len(flat)
                flat.extend(window_texts(tokenizer, texts[doc], WINDOW, STRIDE))
                spans.append((start, len(flat)))
            raw = []
            for first in range(0, len(flat), BATCH):
                batch = flat[first:first+BATCH]
                encoded = tokenizer([query]*len(batch), batch, padding=True, truncation=True,
                                    max_length=PAIR_TOKENS, return_tensors='pt')
                input_tokens += int(encoded['attention_mask'].sum().item())
                padded_tokens += encoded['input_ids'].numel()
                raw.extend(model(**encoded.to(model.device)).logits.flatten().float().cpu().tolist())
                calls += 1
            values = np.array([max(raw[a:b]) for a,b in spans])
            order = np.argsort(-values, kind='stable')
            ranked[qid] = [(top[qid][j], float(values[j])) for j in order]
            windows += len(flat)
            if index % 10 == 0 or index == len(topics):
                print(f'Scored {index}/{len(topics)} full-question topics', flush=True)
    torch.cuda.synchronize()
    cost = dict(topics=len(topics), windows=windows, forward_batches=calls, visible_input_tokens=input_tokens,
                padded_tokens=padded_tokens, score_seconds=perf_counter()-started)
    return ranked, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('topics', 'corpus', 'dense', 'model', 'out', 'audit'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.audit.exists() or args.out.resolve() == args.audit.resolve():
        parser.error('Use distinct fresh output paths')
    with args.topics.open(encoding='utf-8') as stream:
        topics = [json.loads(line) for line in stream if line.strip()]
    ids = {topic['id'] for topic in topics}
    if not topics or len(ids) != len(topics):
        raise ValueError('Expected distinct nonempty topic IDs')
    dense = read_trec_run(args.dense)
    top = {qid: [doc for _, _, doc in dense[qid][:100]] for qid in ids}
    if any(len(pool) != 100 or len(set(pool)) != 100 for pool in top.values()):
        raise ValueError('Expected 100 distinct dense candidates for every topic')
    started = perf_counter()
    texts = read_text(args.corpus, set().union(*map(set, top.values())))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, dtype=torch.bfloat16,
                                                                 local_files_only=True).eval().to('cuda')
    torch.cuda.synchronize()
    load_and_prepare_seconds = perf_counter()-started
    torch.cuda.reset_peak_memory_stats()
    ranked, cost = score_topics(topics, top, texts, tokenizer, model)
    write_trec_run(args.out, ranked, tag='fusion100_full_ce_s17_20261115')
    audit = dict(**cost, load_and_prepare_seconds=load_and_prepare_seconds,
                 peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, gpu=torch.cuda.get_device_name(),
                 hashes={name:file_sha(path) for name,path in {'topics':args.topics,'dense':args.dense,'corpus':args.corpus,
                         'weights':args.model/'model.safetensors','trec':args.out}.items()},
                 recipe=dict(dtype='bfloat16',query='full',query_tokens=QUERY_TOKENS,window=WINDOW,stride=STRIDE,
                             pair_tokens=PAIR_TOKENS,batch=BATCH,pool='max'))
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    write_checkpoint(args.audit, audit)


if __name__ == '__main__':
    main()
