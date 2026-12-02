"""Small same-text numerical audit; no relevance labels or main-index changes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('inputs','model','output'):
        cli.add_argument('--'+key,type=Path,required=True)
    a=cli.parse_args()
    assert not a.output.exists()
    with gzip.open(a.inputs,'rt',encoding='utf8') as stream:
        packet=json.load(stream)
    assert digest(packet['rows'])==packet['sha256']
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    begun=perf_counter()
    tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True,padding_side='left')
    model=AutoModel.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.bfloat16,
                                     attn_implementation='sdpa').eval().to('cuda')
    torch.cuda.synchronize()
    loading=perf_counter()-begun
    raw=tokenizer([packet['instruction']+r['query'] for r in packet['rows']],truncation=True,max_length=512,padding=False)
    items=[]
    for i,r in enumerate(packet['rows']):
        assert hashlib.sha256(np.asarray(raw['input_ids'][i],dtype='int32').tobytes()).hexdigest()==r['token_ids_sha256']
        items.append({k:v[i] for k,v in raw.items()})
    recipes=[('default512',512,False,0),('default2048',2048,False,0),
             ('canonical512',512,True,0),('canonical2048',2048,True,0),('shift1536',512,True,1536)]
    arrays,costs={},{}
    for name,width,canonical,shift in recipes:
        cost=dict(model_inputs=0,forward_batches=0,input_tokens=0,padded_tokens=0,generated_tokens=0,scoring_seconds=0.)
        values=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(0,len(items),4):
            batch=tokenizer.pad(items[i:i+4],padding='max_length',max_length=width,return_tensors='pt').to('cuda')
            assert batch['input_ids'].shape[1]==width and batch['attention_mask'][:,-1].all()
            if canonical:
                batch['position_ids']=(batch['attention_mask'].cumsum(-1)-1).clamp_min(0)+shift
            torch.cuda.synchronize()
            tick=perf_counter()
            with torch.inference_mode():
                hidden=model(**batch,use_cache=False,return_dict=True).last_hidden_state[:,-1].float()
                embedding=torch.nn.functional.normalize(hidden,p=2,dim=-1).cpu().numpy()
            torch.cuda.synchronize()
            cost['scoring_seconds']+=perf_counter()-tick
            cost['model_inputs']+=len(embedding)
            cost['forward_batches']+=1
            cost['input_tokens']+=int(batch['attention_mask'].sum().item())
            cost['padded_tokens']+=int(batch['input_ids'].numel())
            values.append(embedding)
        arrays[name]=np.concatenate(values)
        cost.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        costs[name]=cost
        print('Same-input numerical control',name,len(items),flush=True)
    comparisons={}
    for left,right,label in [('default512','default2048','default_width'),('canonical512','canonical2048','canonical_width'),('canonical512','shift1536','fixed_width_position_shift')]:
        cosine=np.clip((arrays[left]*arrays[right]).sum(1),-1,1)
        comparisons[label]=dict(mean_cosine=float(cosine.mean()),minimum_cosine=float(cosine.min()),
                                 mean_cosine_gap=float((1-cosine).mean()),per_query_cosine=cosine.tolist(),
                                 max_absolute_vector_difference=float(np.max(np.abs(arrays[left]-arrays[right]))))
    original=comparisons['default_width']['mean_cosine_gap']
    controlled=comparisons['canonical_width']['mean_cosine_gap']
    reduction=1-controlled/original if original>0 else None
    explained=reduction is not None and reduction>=.5 and comparisons['canonical_width']['minimum_cosine']>=.99999
    np.savez(a.output.with_suffix('.vectors.npz'),**arrays)
    result=dict(input_sha256=packet['sha256'],rows=[{k:v for k,v in r.items() if k!='query'} for r in packet['rows']],
                comparisons=comparisons,mean_gap_reduction=reduction,registered_explanatory_criterion=explained,
                costs=costs,loading_seconds=loading,driver_seconds=perf_counter()-begun,gpu=torch.cuda.get_device_name(),
                scope='Label-free numerical quality check, not ranking effectiveness, fitting, or a changed primary system')
    with gzip.open(a.output,'wt',encoding='utf8') as stream:
        json.dump(result,stream,allow_nan=False)


if __name__=='__main__':
    main()
