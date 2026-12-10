"""Reconstruct the anchor workload and benchmark exact token-prefix reuse."""
import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
from time import perf_counter

from study_same_year_localization import PUBLIC, ROOT, digest, read_json, sha, write_json


PREFIX = 'anchor_prefix_reuse_20261211'
BATCH = 4


def common_prefix(sequences):
    # At least one fresh token is required for every next-token score.
    limit = min(map(len, sequences)) - 1
    reference = sequences[0]
    for seq in sequences[1:]:
        limit = next((j for j in range(limit) if seq[j] != reference[j]), limit)
    return limit


def padded(lengths):
    return sum(len(group) * max(group) for i in range(0, len(lengths), BATCH) if (group := lengths[i:i+BATCH]))


def workloads(sequences):
    groups = [sequences[::2], sequences[1::2]]
    prefixes = [common_prefix(g) for g in groups]
    total = sum(map(len, sequences))
    return dict(logical_tokens=total, one_prefix=common_prefix(sequences), by_order_prefix=prefixes,
                projected_tokens=total-sum(p*(len(g)-1) for p,g in zip(prefixes,groups,strict=True)),
                interleaved_padded=padded(list(map(len,sequences))),
                grouped_padded=sum(padded(list(map(len,g))) for g in groups),
                cached_padded=sum(p+padded([len(x)-p for x in g]) for p,g in zip(prefixes,groups,strict=True)),
                maximum_length=max(map(len,sequences)))


def prepare(root, work):
    from transformers import AutoTokenizer
    from benchmark_pairwise_replacement_v2 import passages, prompt, strip_html, terms
    from lib_reteco import read_trec_run

    start = perf_counter()
    repo = Path(__file__).resolve().parents[1]
    source = repo / 'results/replacement_v2/candidates_dev.json'
    raw = PUBLIC / 'anchor_reranker_qwen8b_dev100_20261125.json'
    token_dir = root / 'experiments/official-inference-cost-20261203/pointwise-tokenizer'
    timings = token_dir / 'anchor-cost-519.json'
    ledger = {(r['domain'],r['qid']):r['inference'] for r in read_json(timings)}
    archive = read_json(raw)
    archived = {(r['domain'],r['qid']):r for r in archive['per_query']}
    queries = defaultdict(list)
    for row in read_json(source)['queries']:
        queries[row['domain']].append(row)
    tok = AutoTokenizer.from_pretrained(token_dir, local_files_only=True)
    assert 'enable_thinking' in tok.chat_template
    cost, sample, per_input = [], [], {}
    for domain, rows in sorted(queries.items()):
        dense_file = root / 'runs' / f'dense_mxbai_{domain}_dev.trec'
        base_file = root / 'runs' / f'sub_sft_e2bc_{domain}_dev.trec'
        dense, base = read_trec_run(dense_file), read_trec_run(base_file)
        per_input[domain] = dict(dense=sha(dense_file), base=sha(base_file))
        pools = {r['qid']: [doc for _,_,doc in dense[r['qid']][:100]] for r in rows}
        need = set().union(*(set(x) for x in pools.values()))
        texts = {}
        with (root / 'data/track1_tempo' / domain / 'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                d = json.loads(line)
                if d['id'] in need:
                    texts[d['id']] = d['content']
                    if len(texts) == len(need):
                        break
        assert set(texts) == need
        exemplar = min(rows, key=lambda r: digest(['anchor-prefix-speed-v1',domain,r['qid']]))['qid']
        for row in sorted(rows,key=lambda r:r['qid']):
            qid = row['qid']
            key = domain,qid
            query = strip_html(row['query'])
            qterms = terms(query)
            anchor = row['frozen_top10'][4]
            pool = pools[qid]
            assert anchor == archived[key]['anchor'] and set(pool) == set(archived[key]['scores'])
            excerpts = {d: passages(texts[d], qterms)[0] for d in pool}
            options = [d for d in pool if d != anchor]
            prompts = []
            for d in options:
                pair = dict(incumbent_text=excerpts[anchor], challenger_text=excerpts[d])
                for reverse in (False,True):
                    messages = [{'role':'user','content':prompt({'query':query},pair,False,reverse)}]
                    prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            ids = tok(prompts, add_special_tokens=False)['input_ids']
            row_cost = workloads(ids)
            expected = ledger[key]
            assert len(ids) == expected['prompts'] == 198
            assert row_cost['logical_tokens'] == expected['prompt_tokens'], (key,row_cost['logical_tokens'],expected['prompt_tokens'])
            cost.append(dict(domain=domain,qid=qid,**row_cost))
            if qid == exemplar:
                baseline = {doc:s for _,s,doc in base[qid] if doc in pool}
                assert len(baseline) == len(pool)
                sample.append(dict(domain=domain,qid=qid,anchor=anchor,docs=options,pool=pool,baseline=baseline,ids=ids))
        print('Reconstructed domain',domain,len(rows),flush=True)
    assert len(cost) == len(ledger) == len(archived) == 519 and len(sample) == 13
    assert sum(r['logical_tokens'] for r in cost) == archive['inference']['prompt_tokens']
    token_ids = [tok.encode(c,add_special_tokens=False) for c in 'ABC']
    assert all(len(x) == 1 for x in token_ids) and tok.pad_token_id is not None
    work.mkdir(parents=True, exist_ok=True)
    write_json(work/'sample.private.json.gz',dict(rows=sample,sha256=digest(sample), choice_ids=[x[0] for x in token_ids],pad=tok.pad_token_id))
    sources = dict(candidate_manifest=sha(source), original_anchor=sha(raw), original_token_counts=sha(timings),
                   tokenizer=sha(token_dir/'tokenizer.json'), template=sha(token_dir/'tokenizer_config.json'), by_domain=per_input)
    sums = {k:sum(r[k] for r in cost) for k in ('logical_tokens','projected_tokens','interleaved_padded','grouped_padded','cached_padded')}
    write_json(PUBLIC/f'{PREFIX}_workload.json.gz',dict(rows=cost,sums=sums,sample_ids=[(r['domain'],r['qid']) for r in sample],
               sample_sha256=digest(sample),sources=sources,seconds=perf_counter()-start))
    print(sums,flush=True)


def score_schedule(model, row, choice, pad, mode):
    import torch

    ids = row['ids']
    if mode == 'interleaved':
        groups = [list(range(len(ids)))]
    else:
        groups = [list(range(direction,len(ids),2)) for direction in (0,1)]
    results = [None] * len(ids)
    prefill = suffix = cells = real = 0
    for group in groups:
        prefix = common_prefix([ids[i] for i in group]) if mode == 'cached' else 0
        caches = {}
        if prefix:
            base = torch.tensor([ids[group[0]][:prefix]],device='cuda')
            cache = model.model(input_ids=base,use_cache=True).past_key_values
            prefill += 1
            real += prefix
            cells += prefix
        for first in range(0,len(group),BATCH):
            indices = group[first:first+BATCH]
            chunk = [ids[i][prefix:] for i in indices]
            sizes = list(map(len,chunk))
            length = max(sizes)
            x = torch.tensor([p+[pad]*(length-len(p)) for p in chunk],device='cuda')
            attn = torch.tensor([[1]*(prefix+n)+[0]*(length-n) for n in sizes],device='cuda')
            pos = torch.arange(prefix,prefix+length,device='cuda').unsqueeze(0)
            if prefix:
                size = len(indices)
                if size not in caches:
                    current = copy.deepcopy(cache)
                    current.batch_repeat_interleave(size)
                    caches[size] = current
                current = caches[size]
                assert current.get_seq_length() == prefix
            else:
                current = None
            output = model.model(input_ids=x,attention_mask=attn,position_ids=pos,past_key_values=current,use_cache=bool(prefix))
            end = torch.tensor(sizes,device='cuda')-1
            hidden = output.last_hidden_state[torch.arange(len(indices),device='cuda'),end]
            logits = model.lm_head(hidden)[:,choice].float().cpu().tolist()
            if prefix:
                current.crop(-length)
            for i,v in zip(indices,logits,strict=True):
                results[i] = v
            suffix += 1
            real += sum(sizes)
            cells += len(indices)*length
    return dict(logits=results,prefill_forwards=prefill,suffix_forwards=suffix,transformed_tokens=real,padded_slots=cells)


def ranking(row, logits):
    import numpy as np

    x = np.array(logits,dtype=np.float64)
    prob = np.exp(x-x.max(1,keepdims=True))
    prob /= prob.sum(1,keepdims=True)
    log = np.log(np.maximum(prob,1e-6))
    score = ((log[::2,1]-log[::2,0]) + (log[1::2,0]-log[1::2,1])) / 2
    by_document = dict(zip(row['docs'],score,strict=True))
    by_document[row['anchor']] = 0.
    frozen = np.array([row['baseline'][d] for d in row['pool']])
    anchor = np.array([by_document[d] for d in row['pool']])
    def z(v):
        return (v-v.mean())/max(float(v.std()),1e-8)
    ranks = np.argsort(-(.7*z(frozen)+.3*z(anchor)),kind='stable')
    return prob,np.argsort(-anchor,kind='stable').tolist(),ranks[:10].tolist()


def benchmark(root, work):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    packet = read_json(work/'sample.private.json.gz')
    manifest = read_json(PUBLIC/f'{PREFIX}_workload.json.gz')
    rows = packet['rows']
    assert digest(rows) == packet['sha256'] == manifest['sample_sha256']
    stages = ('interleaved','grouped','cached')
    path = root/'models/qwen'
    start = perf_counter()
    model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    torch.cuda.synchronize()
    loading = perf_counter()-start
    assert all(max(p)<model.config.vocab_size for r in rows for p in r['ids'])
    results = []
    with torch.inference_mode():
        warmup = dict(ids=rows[0]['ids'][:8])
        for mode in stages:
            score_schedule(model,warmup,packet['choice_ids'],packet['pad'],mode)
        torch.cuda.synchronize()
        for i,row in enumerate(rows):
            audit = {}
            for mode in stages[i%3:]+stages[:i%3]:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                t = perf_counter()
                result = score_schedule(model,row,packet['choice_ids'],packet['pad'],mode)
                torch.cuda.synchronize()
                audit[mode] = dict(result,seconds=perf_counter()-t,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            c = workloads(row['ids'])
            assert audit['cached']['transformed_tokens']==c['projected_tokens'] and audit['cached']['padded_slots']==c['cached_padded']
            first = audit['interleaved']['logits']
            ref_prob, ranks, top10 = ranking(row,first)
            for mode in stages:
                prob,r,t = ranking(row,audit[mode]['logits'])
                audit[mode].update(max_logit_error=float(np.max(np.abs(np.array(first)-audit[mode]['logits']))),
                                   max_probability_error=float(np.max(np.abs(ref_prob-prob))),
                                   same_anchor_order=r==ranks,same_top10=t==top10,same_top10_members=set(t)==set(top10))
            results.append(dict(domain=row['domain'],qid=row['qid'],workload=c,arms=audit))
            print(row['domain'], {m: round(audit[m]['seconds'],3) for m in stages},
                  'cached top10', audit['cached']['same_top10'], flush=True)
    write_json(PUBLIC/f'{PREFIX}_benchmark.json.gz',dict(rows=results,sample_sha256=packet['sha256'],model_sha256=sha(path/'model.safetensors'),
               hardware=torch.cuda.get_device_name(),model_type=model.config.model_type,load_seconds=loading,batch=BATCH,
               torch=torch.__version__,transformers=transformers.__version__,dtype=str(model.dtype),
               attention=model.config._attn_implementation))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','benchmark'))
    cli.add_argument('--root',default=ROOT,type=Path)
    a=cli.parse_args()
    work=a.root/'experiments/anchor-prefix-reuse-20261211'
    (prepare if a.stage=='prepare' else benchmark)(a.root,work)
