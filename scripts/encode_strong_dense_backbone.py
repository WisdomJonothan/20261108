"""Instrumented frozen last-token query/full-corpus encoding; no relevance labels."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def load(path):
    import gzip
    with gzip.open(path,'rt',encoding='utf8') as stream:
        return json.load(stream)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
    temp.replace(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','model','data-root','work'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--batch',type=int,default=16)
    cli.add_argument('--query-batch',type=int,default=4)
    cli.add_argument('--gpu-fraction',type=float,default=.25)
    cli.add_argument('--domain',action='append')
    cli.add_argument('--queries-only',action='store_true',
                     help='Encode the locked query caps against an existing document index')
    cli.add_argument('--verify-prefix-cache',type=Path,
                     help='Optional execution-only check against an existing same-model prefix cache')
    cli.add_argument('--verify-corpus',type=Path)
    a=cli.parse_args()
    if a.query_batch < 1:
        cli.error('The query batch size must be positive')
    if bool(a.verify_prefix_cache) != bool(a.verify_corpus):
        cli.error('Provide both prefix verification paths or neither')
    a.work.mkdir(parents=True,exist_ok=True)
    packet=load(a.inputs)
    # Same canonical JSON identity used in preparation, including exact query strings.
    h=hashlib.sha256(json.dumps(packet['rows'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert h==packet['sha256']
    manifest=json.loads((a.model/'download-complete.json').read_text(encoding='utf8'))
    assert manifest['revision']=='6b3242ce3928c447b66525b4f2240b6df375321b'
    for item in manifest['files']:
        assert sha(a.model/item['name'])==item['sha256']
    import torch
    import transformers
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(a.gpu_fraction)
    began=perf_counter()
    tokenizer=transformers.AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    model,loading_info=transformers.AutoModel.from_pretrained(a.model,local_files_only=True,
                 torch_dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
    assert not loading_info.get('missing_keys'),loading_info
    assert not loading_info.get('mismatched_keys'),loading_info
    assert all(k.startswith('lm_head.') for k in loading_info.get('unexpected_keys',[])),loading_info
    model=model.eval().to('cuda')
    dim=int(model.config.hidden_size)
    assert dim==2048
    torch.cuda.synchronize()
    loading=perf_counter()-began
    identity=dict(model_manifest_sha256=sha(a.model/'download-complete.json'),
                  model_revision=manifest['revision'],hidden_size=dim,pooling='last_token_float32_l2',
                  model_dtype='bfloat16',padding_side='left',document_cap=512,character_cap=51200,
                  gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,transformers_version=transformers.__version__)
    write(a.work/'runtime.json',dict(identity=identity,loading_seconds=loading,loading_info=loading_info,
                pooling_metadata_dimension=json.loads((a.model/'1_Pooling/config.json').read_text())['word_embedding_dimension'],
                scope='Actual model config/output is 2048-dimensional; metadata pooling dimension is retained verbatim for provenance'))

    def cost():
        return dict(model_inputs=0,forward_batches=0,input_tokens=0,padded_tokens=0,generated_tokens=0,
                    scoring_seconds=0.,empty_inputs=0,token_cap_reached=0,character_cap_binds=0)

    def infer(texts,cap,account,token_records=None):
        encoded=tokenizer(texts,truncation=True,max_length=cap,padding=False,return_attention_mask=True)
        account['token_cap_reached']+=sum(len(ids)==cap for ids in encoded['input_ids'])
        for i,ids in enumerate(encoded['input_ids']):
            if not ids:
                encoded['input_ids'][i]=[tokenizer.eos_token_id]
                encoded['attention_mask'][i]=[1]
                account['empty_inputs']+=1
        if token_records is not None:
            token_records.extend(dict(input_tokens=len(ids),token_ids_sha256=hashlib.sha256(np.asarray(ids,dtype='int32').tobytes()).hexdigest())
                                 for ids in encoded['input_ids'])
        batch=tokenizer.pad(encoded,padding=True,return_tensors='pt').to('cuda')
        torch.cuda.synchronize()
        tick=perf_counter()
        with torch.inference_mode():
            states=model(**batch,use_cache=False,return_dict=True).last_hidden_state
            vectors=torch.nn.functional.normalize(states[:,-1].float(),p=2,dim=-1).cpu().numpy()
        torch.cuda.synchronize()
        account['scoring_seconds']+=perf_counter()-tick
        account['model_inputs']+=len(texts)
        account['forward_batches']+=1
        account['input_tokens']+=int(batch['attention_mask'].sum().item())
        account['padded_tokens']+=int(batch['input_ids'].numel())
        assert np.isfinite(vectors).all() and vectors.shape==(len(texts),dim)
        assert np.max(np.abs(np.linalg.norm(vectors,axis=1)-1))<1e-5
        return vectors

    for cap in packet['query_caps']:
        target=a.work/f'queries-{cap}.npy'
        profile=a.work/f'query-profile-{cap}.json'
        if target.exists():
            previous=json.loads(profile.read_text(encoding='utf8'))
            assert previous['query_sha256']==packet['sha256'] and previous['model_manifest_sha256']==identity['model_manifest_sha256']
            legacy_batch=1 if previous['cost']['forward_batches']==len(packet['rows']) else 4
            assert previous.get('query_batch',legacy_batch)==a.query_batch or len(packet['rows'])==1
            assert sha(target)==previous['vector_sha256']
            continue
        account=cost()
        torch.cuda.reset_peak_memory_stats()
        arrays=[]
        token_records=[]
        for start in range(0,len(packet['rows']),a.query_batch):
            texts=[packet['instruction']+r['query'] for r in packet['rows'][start:start+a.query_batch]]
            arrays.append(infer(texts,cap,account,token_records))
        np.save(target,np.concatenate(arrays))
        write(profile,dict(cost=account,query_batch=a.query_batch,query_sha256=packet['sha256'],model_manifest_sha256=identity['model_manifest_sha256'],
                  token_records=token_records,
                  vector_sha256=sha(target),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        print('Frozen native backbone query cap',cap,len(packet['rows']),flush=True)

    if a.queries_only:
        return
    if {2048,512}.issubset(packet['query_caps']):
        long=json.loads((a.work/'query-profile-2048.json').read_text(encoding='utf8'))
        short=json.loads((a.work/'query-profile-512.json').read_text(encoding='utf8'))
        same=np.array([x['token_ids_sha256']==y['token_ids_sha256'] for x,y in zip(long['token_records'],short['token_records'],strict=True)])
        left=np.load(a.work/'queries-2048.npy')
        right=np.load(a.work/'queries-512.npy')
        cosine=(left*right).sum(1)
        write(a.work/'query-context-control.json',dict(queries=len(same),identical_token_inputs=int(same.sum()),
              changed_token_inputs=int((~same).sum()),
              same_input_cosine_min=float(cosine[same].min()) if same.any() else None,
              changed_input_cosine_mean=float(cosine[~same].mean()) if (~same).any() else None,
              scope='Separate actual extra question context from padding/kernel numerical differences; no fitting or labels'))

    if a.verify_prefix_cache:
        # This optional check is used only by the separately launched parallel
        # worker. The already running primary process and its vectors stay fixed.
        first=[]
        with a.verify_corpus.open(encoding='utf8') as stream:
            for line in stream:
                if line.strip():
                    first.append(json.loads(line))
                if len(first)==a.batch:
                    break
        assert len(first)==a.batch
        account=cost()
        values=infer([r['content'][:51200] for r in first],512,account).astype('float16').astype('float32')
        reference=np.load(a.verify_prefix_cache,mmap_mode='r')[:a.batch].astype('float32')
        assert values.shape==reference.shape
        left=values/np.linalg.norm(values,axis=1,keepdims=True)
        right=reference/np.linalg.norm(reference,axis=1,keepdims=True)
        cosine=np.clip((left*right).sum(1),-1,1)
        passed=bool(cosine.min()>=.99999)
        write(a.work/'prefix-replication.json',dict(rows=len(first),cost=account,
              reference_cache_sha256=sha(a.verify_prefix_cache),ordered_ids_sha256=hashlib.sha256(json.dumps([r['id'] for r in first],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
              minimum_normalized_cosine=float(cosine.min()),mean_normalized_cosine=float(cosine.mean()),
              maximum_cached_value_difference=float(np.max(np.abs(values-reference))),
              passed=passed,criterion='Minimum normalized cache cosine >=0.99999; no quality labels',
              scope='Execution-only secondary-GPU prefix replication, not a ranking improvement'))
        assert passed,'Parallel GPU prefix check failed; primary worker remains unchanged'
        print('Parallel GPU prefix cache check passed',len(first),flush=True)

    for domain in a.domain or sorted(packet['source_corpora']):
        folder=a.work/domain
        folder.mkdir(exist_ok=True)
        corpus=a.data_root/domain/'documents.jsonl'
        assert sha(corpus)==packet['source_corpora'][domain]['corpus_sha256']
        signature={k:v for k,v in identity.items() if k not in ('gpu','torch_version','transformers_version')}
        signature.update(corpus_sha256=packet['source_corpora'][domain]['corpus_sha256'],batch=a.batch,index_dtype='float16')
        target=folder/'documents.fp16.npy'
        progress=folder/'document-progress.json'
        partial=folder/'documents.partial.npy'
        profile=folder/'document-profile.json'
        if target.exists():
            previous=json.loads(profile.read_text(encoding='utf8'))
            assert previous['signature']==signature and sha(target)==previous['vector_sha256']
            continue
        with corpus.open(encoding='utf8') as stream:
            documents=[json.loads(line) for line in stream if line.strip()]
        source_ids=[r['id'] for r in documents]
        assert len(source_ids)==len(set(source_ids))
        if progress.exists():
            previous=json.loads(progress.read_text(encoding='utf8'))
            assert previous['signature']==signature
            offset,account=previous['completed'],previous['cost']
            matrix=np.lib.format.open_memmap(partial,mode='r+')
            quant_error=previous['max_quantization_norm_error']
            state=previous
        else:
            offset=0
            account=cost()
            quant_error=0.
            matrix=np.lib.format.open_memmap(partial,mode='w+',dtype='float16',shape=(len(documents),dim))
        assert matrix.shape==(len(documents),dim)
        tick=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for start in range(offset,len(documents),a.batch):
            group=documents[start:start+a.batch]
            account['character_cap_binds']+=sum(len(r['content'])>51200 for r in group)
            values=infer([r['content'][:51200] for r in group],512,account)
            half=values.astype('float16')
            quant_error=max(quant_error,float(np.max(np.abs(np.linalg.norm(half.astype('float32'),axis=1)-1))))
            assert quant_error<.001
            matrix[start:start+len(values)]=half
            completed=start+len(values)
            if account['forward_batches']%128==0 or completed==len(documents):
                matrix.flush()
                state=dict(signature=signature,completed=completed,total_documents=len(documents),cost=account,
                           max_quantization_norm_error=quant_error,session_start_offset=offset,
                           session_wall_seconds=perf_counter()-tick,gpu=identity['gpu'],
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                write(progress,state)
                print('Native full backbone corpus',domain,completed,'/',len(documents),
                      'neural_seconds',round(account['scoring_seconds'],2),flush=True)
        del matrix
        state.update(vector_sha256=sha(partial),ordered_ids_sha256=hashlib.sha256(json.dumps(source_ids,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        write(profile,state)
        partial.replace(target)
        print('Native full backbone corpus complete',domain,flush=True)


if __name__=='__main__':
    main()
