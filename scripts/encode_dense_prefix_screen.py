"""Embed frozen, prepared first/tail windows without modifying any model weights."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from conditional_residual_retrieval import load,save,file_sha
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/dense-prefix-screen-20261202'))
    cli.add_argument('--model',type=Path,default=Path('D:/RETECO/models/mxbai-embed-large-v1'))
    a=cli.parse_args()
    if (a.work/'window-vectors.npy').exists():
        raise ValueError('Keep the existing inference output')
    p=load(a.work/'prepared.private.json.gz')
    assert digest([p['rows'],p['documents']])==p['sha256']
    assert file_sha(a.model/'model.safetensors')==p['model_sha256']
    assert file_sha(a.model/'tokenizer.json')==p['tokenizer_sha256']
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    began=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    model=AutoModel.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16,
                                    attn_implementation='sdpa').eval().to('cuda')
    torch.cuda.synchronize()
    loading=perf_counter()-began
    ids,rows=[],[]
    assert model.config.model_type=='bert'
    assert tokenizer('',add_special_tokens=True)['input_ids']==[tokenizer.cls_token_id,tokenizer.sep_token_id]
    for d in p['documents']:
        for window in d['windows']:
            tokens=[tokenizer.cls_token_id,*window['content_ids'],tokenizer.sep_token_id]
            encoded=dict(input_ids=tokens,attention_mask=[1]*len(tokens),token_type_ids=[0]*len(tokens))
            assert len(encoded['input_ids'])<=512
            ids.append(encoded)
            rows.append(dict(domain=d['domain'],docid=d['docid'],start=window['start']))
    vectors=[]
    cost=dict(model_inputs=0,forward_batches=0,input_tokens=0,padded_tokens=0,generated_tokens=0,scoring_seconds=0.)
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,len(ids),32):
        batch=tokenizer.pad(ids[i:i+32],padding=True,return_tensors='pt').to('cuda')
        torch.cuda.synchronize()
        tick=perf_counter()
        with torch.inference_mode():
            hidden=model(**batch).last_hidden_state.float()
            mask=batch['attention_mask'].unsqueeze(-1).float()
            embedding=torch.nn.functional.normalize((hidden*mask).sum(1)/mask.sum(1),p=2,dim=-1)
            vectors.append(embedding.cpu().numpy())
        torch.cuda.synchronize()
        cost['scoring_seconds']+=perf_counter()-tick
        cost['model_inputs']+=len(batch['input_ids'])
        cost['forward_batches']+=1
        cost['input_tokens']+=int(batch['attention_mask'].sum().item())
        cost['padded_tokens']+=int(batch['input_ids'].numel())
        if (i//32+1)%32==0:
            print('Frozen positive-only diagnostic windows',cost['model_inputs'],'/',len(ids),flush=True)
    output=np.concatenate(vectors)
    assert np.isfinite(output).all() and np.max(np.abs(np.linalg.norm(output,axis=1)-1))<1e-5
    np.save(a.work/'window-vectors.npy',output)
    save(a.work/'window-profile.json.gz',dict(rows=rows,sha256=digest(rows),prepared_sha256=p['sha256'],
          vector_sha256=file_sha(a.work/'window-vectors.npy'),cost=cost,loading_seconds=loading,
          process_seconds=perf_counter()-began,gpu=torch.cuda.get_device_name(),dtype='bfloat16; float32 masked pooling and normalization',
          peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
          scope='Privileged TRAIN screening only; frozen encoder, no training, zero generated text'))
    print('Diagnostic window embeddings frozen',len(rows),flush=True)


if __name__=='__main__':
    main()
