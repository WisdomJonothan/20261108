"""Encode only QASPER's projected paper paragraphs and original questions with frozen mxbai."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from conditional_residual_retrieval import file_sha, load
from prepare_qasper_paragraph_transfer import PUBLIC, WORK
from score_query_fusion_ce import digest


PREFIX='Represent this sentence for searching relevant passages: '


def encode(work,model_dir):
    inputs=load(work/'legal-inputs.private.json.gz')
    lock=json.loads((PUBLIC/'qasper_paragraph_input_lock_20261203.json').read_text(encoding='utf8'))
    assert digest(inputs['corpus'])==lock['corpus_rows_sha256'] and digest(inputs['topics'])==lock['queries_sha256']
    identity=dict(model_hashes={'model.safetensors':'36bfa45da00eb762ef9feebe4cff315ec779efadd08da11846bef5ba5b59b8f8'},
                  tokenizer_sha256='d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66')
    assert file_sha(model_dir/'model.safetensors')==identity['model_hashes']['model.safetensors']
    assert file_sha(model_dir/'tokenizer.json')==identity['tokenizer_sha256']
    start=perf_counter()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.5)
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    model=AutoModel.from_pretrained(model_dir,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().cuda()
    torch.cuda.synchronize()
    report=dict(model=identity['model_hashes'],tokenizer=identity['tokenizer_sha256'],gpu=torch.cuda.get_device_name(),
                setup_seconds=perf_counter()-start,query_prefix=PREFIX,dtype='bfloat16',max_length=512,generated_tokens=0,api_calls=0)
    for tag,texts,batch in [('documents',[r['text'] for r in inputs['corpus']],16),
                           ('queries',[PREFIX+r['query'] for r in inputs['topics']],1)]:
        torch.cuda.reset_peak_memory_stats()
        dest=work/(tag+'.npy')
        array=np.lib.format.open_memmap(dest.with_suffix('.part'),mode='w+',dtype=np.float32,shape=(len(texts),1024))
        tokens=padded=calls=0
        start=perf_counter()
        for i in range(0,len(texts),batch):
            x=tokenizer(texts[i:i+batch],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                hidden=model(**x).last_hidden_state
                mask=x.attention_mask.unsqueeze(-1).float()
                pooled=torch.nn.functional.normalize((hidden.float()*mask).sum(1)/mask.sum(1),dim=-1)
                array[i:i+batch]=pooled.cpu().numpy()
            calls+=1;tokens+=int(x.attention_mask.sum());padded+=x.input_ids.numel()
            if i and i%2048==0:
                print('QASPER',tag,i,'/',len(texts),flush=True)
        array.flush();del array
        dest.with_suffix('.part').replace(dest)
        report[tag]=dict(sequences=len(texts),forwards=calls,input_tokens=tokens,padded_tokens=padded,
                         seconds=perf_counter()-start,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,sha256=file_sha(dest))
    (work/'encoding-cost.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Completed QASPER encodings',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=WORK)
    cli.add_argument('--model',type=Path,default=Path('D:/RETECO/models/mxbai-embed-large-v1'))
    args=cli.parse_args();encode(args.work,args.model)
