"""Instrumented, resumable mean-pooled encoding of pinned complete BRIGHT corpora."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import perf_counter
import numpy as np

from prepare_bright_full_pipeline import DOMAINS


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, packet):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(packet,indent=2)+'\n',encoding='utf8')
    temp.replace(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--model',type=Path,default=Path('D:/RETECO/models/mxbai-embed-large-v1'))
    cli.add_argument('--batch',type=int,default=16)
    cli.add_argument('--domain',action='append',choices=DOMAINS,help='Encode available collections; the registered full evaluation still requires all twelve')
    a=cli.parse_args()
    # Preparation alone needs PyArrow. Its import does not belong in encoder execution.
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.5)
    start=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=AutoModel.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16,
                                   attn_implementation='sdpa').eval().to('cuda')
    model_hashes={p.name:sha(p) for p in sorted(a.model.glob('*.safetensors'))}
    assert model_hashes
    identity=dict(model_hashes=model_hashes,tokenizer_sha256=sha(a.model/'tokenizer.json'),
                  pooling='masked_mean_float32_l2',dtype='bfloat16',max_length=512,prefix='',batch=a.batch)
    loading=perf_counter()-start
    profiles={}
    for domain in a.domain or DOMAINS:
        folder=a.work/domain
        corpus=folder/'data/track1_tempo'/domain/'documents.jsonl'
        signature=dict(identity,corpus_sha256=sha(corpus))
        final=folder/'documents.npy'
        profile=folder/'document-profile.json'
        progress=folder/'document-progress.json'
        partial=folder/'documents.partial.npy'
        if final.exists():
            stored=json.loads(profile.read_text(encoding='utf8'))
            assert stored['signature']==signature
            profiles[domain]=stored
            continue
        shared=None
        for peer in a.work.glob('*/document-profile.json'):
            candidate=json.loads(peer.read_text(encoding='utf8'))
            source=peer.parent/'documents.npy'
            if candidate['signature']==signature and source.exists():
                assert sha(source)==candidate['embedding_sha256']
                shared=(source,candidate)
                break
        if shared is not None:
            source,candidate=shared
            try:
                os.link(source,final)
            except OSError:
                shutil.copyfile(source,final)
            reused=dict(candidate,reused_embedding_from=source.parent.name,
                        logical_source_cost=candidate['cost'],
                        cost=dict(model_inputs=0,input_tokens=0,padded_tokens=0,forward_batches=0,scoring_seconds=0.),
                        prior_sessions=[],session_wall_seconds=0.)
            write(profile,reused)
            profiles[domain]=reused
            print('Reuse identical verified corpus encoding',domain,'from',source.parent.name,flush=True)
            continue
        with corpus.open(encoding='utf8') as stream:
            rows=[json.loads(line) for line in stream if line.strip()]
        shape=(len(rows),int(model.config.hidden_size))
        if progress.exists():
            stored=json.loads(progress.read_text(encoding='utf8'))
            assert stored['signature']==signature
            offset,cost=stored['completed'],stored['cost']
            prior_sessions=list(stored.get('prior_sessions',[]))
            prior_sessions.append(dict(gpu=stored['gpu'],completed=offset,cumulative_cost_at_checkpoint=dict(cost),
                         session_wall_seconds=stored['session_wall_seconds'],
                         peak_allocated_mib=stored['peak_allocated_mib'],peak_reserved_mib=stored['peak_reserved_mib']))
            matrix=np.lib.format.open_memmap(partial,mode='r+')
            assert matrix.shape==shape
        else:
            offset=0
            prior_sessions=[]
            cost=dict(model_inputs=0,input_tokens=0,padded_tokens=0,forward_batches=0,scoring_seconds=0.)
            matrix=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=shape)
        begun=perf_counter()
        torch.cuda.reset_peak_memory_stats()
        for i in range(offset,len(rows),a.batch):
            batch=tokenizer([r['content'] for r in rows[i:i+a.batch]],padding=True,truncation=True,
                            max_length=512,return_tensors='pt').to('cuda')
            clock=perf_counter()
            with torch.inference_mode():
                hidden=model(**batch).last_hidden_state
                mask=batch['attention_mask'].unsqueeze(-1).float()
                vectors=torch.nn.functional.normalize((hidden.float()*mask).sum(1)/mask.sum(1),p=2,dim=-1)
                values=vectors.float().cpu().numpy()
            torch.cuda.synchronize()
            cost['scoring_seconds']+=perf_counter()-clock
            matrix[i:i+len(values)]=values
            cost['model_inputs']+=len(values)
            cost['forward_batches']+=1
            cost['input_tokens']+=int(batch['attention_mask'].sum().item())
            cost['padded_tokens']+=int(batch['input_ids'].numel())
            completed=i+len(values)
            if cost['forward_batches']%128==0 or completed==len(rows):
                matrix.flush()
                state=dict(signature=signature,completed=completed,cost=cost,
                           prior_sessions=prior_sessions,session_start_offset=offset,
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                           gpu=torch.cuda.get_device_name(),session_wall_seconds=perf_counter()-begun)
                write(progress,state)
                print('BRIGHT complete corpus',domain,completed,'/',len(rows),'scoring_seconds',round(cost['scoring_seconds'],2),flush=True)
        del matrix
        partial.replace(final)
        state.update(embedding_sha256=sha(final),generated_tokens=0,loading_seconds_shared=loading)
        write(profile,state)
        profiles[domain]=state
        write(a.work/'document-profiles.json',dict(identity=identity,profiles=profiles,
              process_wall_seconds=perf_counter()-start,scope='One-time corpus encoding, not per-query inference'))
    print('All full-corpus document embeddings complete',flush=True)


if __name__=='__main__':
    main()
