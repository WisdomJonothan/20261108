"""Measure the fixed label-free 24-question core cost sample on one workstation.

All quality runs remain unchanged. Cached, verified production query vectors
drive the CPU search timing; separately measured batch-one query encoding is a
stage estimate, not a new effectiveness run. CE uses the fixed production100.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from conditional_residual_retrieval import load, file_sha, top_stable
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--encoder', type=Path, default=Path('D:/RETECO/models/mxbai-embed-large-v1'))
    cli.add_argument('--adapter', type=Path, default=Path('D:/RETECO/experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt'))
    cli.add_argument('--zero-model', type=Path, required=True)
    cli.add_argument('--tuned-model', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    public = Path(__file__).resolve().parents[1]/'results/analysis'
    lock = json.loads((public/'bright_cost_benchmark_lock_20261202.json').read_text())
    plan = json.loads((public/'bright_full_pipeline_query_lock_20261202.json').read_text())
    legal = load(a.work/'queries.private.json.gz')
    assert digest(legal['rows']) == legal['input_sha256']
    lookup = {(r['domain'],r['qid']): (i,r) for i,r in enumerate(legal['rows'])}
    domains = list(dict.fromkeys(r['domain'] for r in lock['rows']))
    # Keep this cost sample behind the all-domain prediction gate as registered.
    production_cost = {}
    for domain in domains:
        p = load(public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz')
        assert p['no_gold_read'] and digest(p['rows']) == p['sha256']
        production_cost.update({(domain,r['qid']):r['logical_cost'] for r in p['rows']})
    assert file_sha(a.adapter) == plan['query_adapter_sha256']
    first_profile = json.loads((a.work/domains[0]/'document-profile.json').read_text())
    assert {p.name:file_sha(p) for p in a.encoder.glob('*.safetensors')} == first_profile['signature']['model_hashes']
    assert file_sha(a.encoder/'tokenizer.json') == first_profile['signature']['tokenizer_sha256']
    assert file_sha(a.zero_model/'model.safetensors') == plan['zero_ce_sha256']
    assert file_sha(a.tuned_model/'model.safetensors') == plan['canonical_ce_sha256']
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from train_step_query_adapter import PREFIX, install_adapters, reset_adapters, load_adapter, query_vectors
    from train_ce import split_raw_query, compose_query, clean_query
    from run_chunk_rerank import windows_of
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.8)
    begun = perf_counter()
    tick = perf_counter()
    tok = AutoTokenizer.from_pretrained(a.encoder,local_files_only=True)
    encoder = AutoModel.from_pretrained(a.encoder,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
    paths = install_adapters(encoder)
    state = torch.load(a.adapter,map_location='cpu',weights_only=True)
    encoded = [tok(PREFIX+lookup[r['domain'],r['qid']][1]['query'],truncation=True,max_length=512) for r in lock['rows']]
    torch.cuda.synchronize()
    encoder_loading_seconds = perf_counter()-tick
    records = {(r['domain'],r['qid']): dict(domain=r['domain'],qid=r['qid'],query={},search={},ce={}) for r in lock['rows']}
    for arm in ('frozen','adapted'):
        reset_adapters(paths) if arm == 'frozen' else load_adapter(paths,state)
        for i, r in enumerate(lock['rows']):
            _, profile = query_vectors(encoder,tok,encoded,[i])
            records[r['domain'],r['qid']]['query'][arm] = profile
    # Keep the query encoder resident while measuring CE so its weights are
    # included in the deployed core's GPU-memory peaks.
    torch.cuda.empty_cache()
    retrieval, texts = {}, {}
    for domain in domains:
        retrieval[domain] = load(a.work/domain/'retrieval.json.gz')
        profile = json.loads((a.work/domain/'document-profile.json').read_text())
        path = a.work/domain/'documents.npy'
        assert file_sha(path) == profile['embedding_sha256']
        corpus = a.work/domain/'data/track1_tempo'/domain/'documents.jsonl'
        assert file_sha(corpus) == profile['signature']['corpus_sha256']
        rows = [json.loads(line) for line in corpus.open(encoding='utf8') if line.strip()]
        ids = [r['id'] for r in rows]
        # Explicit resident copy; loading/page-in is a separately reported setup.
        tick = perf_counter()
        matrix = np.array(np.load(path,mmap_mode='r'),dtype='float32',copy=True)
        setup = perf_counter()-tick
        wanted = {doc for r in retrieval[domain]['rows'] if (domain,r['qid']) in records for doc in r['docs']}
        texts[domain] = {r['id']:r['content'] for r in rows if r['id'] in wanted}
        idindex = {doc:i for i,doc in enumerate(ids)}
        for arm in ('frozen','adapted'):
            query_path = a.work/f'query-encoder/vectors-{arm}.npy'
            assert file_sha(query_path) == retrieval[domain]['query_vector_sha256'][arm]
            vectors = np.load(query_path)
            for r in lock['rows']:
                if r['domain'] != domain:
                    continue
                position, query = lookup[domain,r['qid']]
                tick = perf_counter()
                with threadpool_limits(limits=4):
                    values = vectors[position] @ matrix.T
                values[[idindex[d] for d in query.get('excluded_ids') or [] if d in idindex]] = -np.inf
                chosen = [ids[i] for i in top_stable(values,100)]
                elapsed = perf_counter()-tick
                production = next(x for x in retrieval[domain]['rows'] if x['qid'] == r['qid'])['pools'][arm]
                records[domain,r['qid']]['search'][arm] = dict(seconds=elapsed,index_page_in_seconds=setup,
                    production_pool_overlap=len(set(chosen)&set(production)),documents=len(ids),cpu_threads=4)
        del matrix,rows
    loadings = {}
    for ce_arm, model_path in [('zero',a.zero_model),('tuned',a.tuned_model)]:
        tick = perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_path,local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float16).eval().to('cuda')
        torch.cuda.synchronize()
        loadings[ce_arm] = perf_counter()-tick
        for r in lock['rows']:
            key = r['domain'],r['qid']
            query = lookup[key][1]['query']
            title,body = split_raw_query(query)
            query = compose_query(clean_query(title),clean_query(body),'title',256)
            query = tokenizer.decode(tokenizer(query,add_special_tokens=False,truncation=True,max_length=256)['input_ids'])
            source = next(x for x in retrieval[r['domain']]['rows'] if x['qid'] == r['qid'])
            for encoder_arm in ('frozen','adapted'):
                tick = perf_counter()
                chunks = [chunk for doc in source['pools'][encoder_arm] for chunk in windows_of(tokenizer,texts[r['domain']][doc],250,192)]
                flat = tokenizer([query]*len(chunks),chunks,padding=False,truncation=True,max_length=510)
                expected = production_cost[key][encoder_arm+'/'+ce_arm]
                assert len(chunks) == expected['model_inputs']
                assert sum(map(len,flat['input_ids'])) == expected['input_tokens']
                preparation = perf_counter()-tick
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = perf_counter()
                padded = forwards = 0
                with torch.inference_mode():
                    for start in range(0,len(chunks),32):
                        batch = tokenizer.pad([{k:v[i] for k,v in flat.items()} for i in range(start,min(start+32,len(chunks)))],padding=True,return_tensors='pt').to('cuda')
                        model(**batch).logits.float().cpu()
                        padded += batch['input_ids'].numel()
                        forwards += 1
                torch.cuda.synchronize()
                elapsed = perf_counter()-tick
                records[key]['ce'][encoder_arm+'/'+ce_arm] = dict(model_inputs=len(chunks),forward_batches=forwards,
                    input_tokens=sum(map(len,flat['input_ids'])),padded_tokens=padded,generated_tokens=0,
                    preparation_seconds=preparation,inference_seconds=elapsed,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        del model
        torch.cuda.empty_cache()
    summary = {}
    for cell in lock['cells']:
        arm = cell.split('/')[0]
        latency = [v['query'][arm]['seconds']+v['search'][arm]['seconds']+v['ce'][cell]['inference_seconds']+v['ce'][cell]['preparation_seconds'] for v in records.values()]
        summary[cell] = dict(questions=len(latency),mean_stage_sum_seconds=float(np.mean(latency)),median_stage_sum_seconds=float(np.median(latency)),p95_stage_sum_seconds=float(np.quantile(latency,.95)),
            amortized_questions_per_second=1/float(np.mean(latency)),resource_hours_per1000=float(np.mean(latency))*1000/3600,
            gpu_stage_hours_per1000=float(np.mean([v['query'][arm]['seconds']+v['ce'][cell]['inference_seconds'] for v in records.values()]))*1000/3600,
            mean_model_input_sequences=1+float(np.mean([v['ce'][cell]['model_inputs'] for v in records.values()])),
            mean_model_forward_batches=1+float(np.mean([v['ce'][cell]['forward_batches'] for v in records.values()])),
            mean_input_tokens=float(np.mean([v['query'][arm]['input_tokens']+v['ce'][cell]['input_tokens'] for v in records.values()])),
            mean_padded_tokens=float(np.mean([v['query'][arm]['padded_tokens']+v['ce'][cell]['padded_tokens'] for v in records.values()])),
            peak_allocated_mib=max(v['ce'][cell]['peak_allocated_mib'] for v in records.values()),
            per_collection_mean_stage_sum_seconds={domain: float(np.mean([s for s,v in zip(latency,records.values(),strict=True) if v['domain']==domain])) for domain in domains})
        counts = {domain:sum(r['domain']==domain for r in legal['rows']) for domain in domains}
        weighted = sum(summary[cell]['per_collection_mean_stage_sum_seconds'][domain]*counts[domain] for domain in domains)/len(legal['rows'])
        summary[cell]['collection_query_count_weighted_mean_estimate_seconds'] = weighted
        summary[cell]['sample_scope'] = 'Two queries per collection: raw sample means equally weight collections; the separate weighted mean estimates pinned-release question mix'
    result = dict(rows=list(records.values()),summary=summary,manifest_sha256=file_sha(public/'bright_cost_benchmark_lock_20261202.json'),
        gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,encoder_loading_seconds=encoder_loading_seconds,ce_loading_seconds=loadings,
        driver_seconds=perf_counter()-begun,paid_api_requests=0,generated_tokens=0,
        latency_scope='Measured single-question stage sums, resident models/index; query encoder remains resident during CE memory measurement. Cached production query vectors drive search and production candidates drive CE. Separate encoder forward timing; no new effectiveness predictions or direct end-to-end wall-clock claim.',
        tariff='Monetary GPU cost requires an explicit rate; API charge is zero. One-time corpus indexing and cold loads are excluded from online stage sums.')
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
