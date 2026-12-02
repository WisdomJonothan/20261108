"""Score locked native pools using token MaxSim and a same-forward centroid control."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import string
from time import perf_counter

import numpy as np

from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from score_query_fusion_ce import digest


def prepare(root,work,public):
    from train_ce import clean_query, compose_query, split_raw_query

    plan=json.loads((public/'native_crossfit_assignment_20261203.json').read_text())
    expected={(r['domain'],r['qid']):r['fold'] for r in plan['rows']}
    rows=[]
    for fold in range(3):
        raw=load(root/f'experiments/native-crossfit-20261203/fold{fold}/held-inputs.private.json.gz')
        prep=json.loads((public/f'native_crossfit_fold{fold}_preparation_20261203.json').read_text())
        assert digest(raw['rows'])==raw['input_sha256']==prep['held_input_sha256']
        for r in raw['rows']:
            assert expected[r['domain'],r['qid']]==fold and len(set(r['docs']))==len(r['docs'])==100
            title,body=split_raw_query(r['query'])
            text=compose_query(clean_query(title),clean_query(body),'title',256)
            rows.append(dict(domain=r['domain'],qid=r['qid'],fold=fold,query=text,docs=r['docs']))
    rows.sort(key=lambda r:(r['domain'],r['qid']))
    assert len(rows)==len(expected)==1211
    source=load(root/'experiments/strong-dense-backbone-20261202/queries.private.json.gz')
    model=work/'model'
    files=('artifact.metadata','config.json','model.safetensors','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt')
    hashes={f:file_sha(model/f) for f in files}
    assert hashes['model.safetensors']=='3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017'
    manifest=dict(assignment_sha256=plan['sha256'],input_sha256=digest(rows),model_sha256=hashes,
        revision='c1e84128e85ef755c096a95bdb06b47793b13acf',
        source_corpora={d:source['source_corpora'][d]['corpus_sha256'] for d in DOMAINS},
        populations={d:dict(queries=sum(r['domain']==d for r in rows),
                    unique_documents=len({doc for r in rows if r['domain']==d for doc in r['docs']})) for d in DOMAINS})
    save(work/'inputs.private.json.gz',dict(rows=rows,sha256=digest(rows)))
    for p in (public/'native_token_match_lock_20261203.json',work/'lock.json'):
        if p.exists():
            assert json.loads(p.read_text())==manifest
        p.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Native token matching prepared',len(rows),sum(v['unique_documents'] for v in manifest['populations'].values()))


def score(work,corpus_root):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer,BertConfig,BertModel
    from torch.nn import functional as F

    started=perf_counter()
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.backends.cuda.matmul.allow_tf32=False
    lock=json.loads((work/'lock.json').read_text())
    raw=load(work/'inputs.private.json.gz')
    assert digest(raw['rows'])==raw['sha256']==lock['input_sha256']
    weights=work/'model'
    for name,sha in lock['model_sha256'].items():
        assert file_sha(weights/name)==sha
    meta=json.loads((weights/'artifact.metadata').read_text())
    assert (meta['query_maxlen'],meta['doc_maxlen'],meta['dim'],meta['mask_punctuation'],meta['attend_to_mask_tokens'])==(32,180,128,True,False)
    tokenizer=AutoTokenizer.from_pretrained(weights,local_files_only=True)
    state=load_file(weights/'model.safetensors')
    encoder=BertModel(BertConfig.from_pretrained(weights,local_files_only=True),
                      add_pooling_layer='bert.pooler.dense.weight' in state)
    linear=torch.nn.Linear(768,128,bias=False)
    bert={k.removeprefix('bert.'):v for k,v in state.items() if k.startswith('bert.')}
    assert set(state)-{'bert.'+k for k in bert}=={'linear.weight'}
    for k in ('embeddings.position_ids','embeddings.token_type_ids'):
        if k in bert and k not in encoder.state_dict():
            assert torch.equal(bert[k],getattr(encoder.embeddings,k.split('.')[-1]))
            del bert[k]
    encoder.load_state_dict(bert,strict=True)
    linear.load_state_dict({'weight':state['linear.weight']},strict=True)
    encoder.eval().to('cuda')
    linear.eval().to('cuda')
    del state,bert
    punctuation={tokenizer.encode(c,add_special_tokens=False)[0] for c in string.punctuation}
    qmarker,dmarker=tokenizer.convert_tokens_to_ids(['[unused0]','[unused1]'])
    assert (qmarker,dmarker)==(1,2)
    def counts():
        return dict(inputs=0,forwards=0,input_tokens=0,padded_tokens=0,expansion_tokens=0,seconds=0.)
    def encode(texts,is_query,cost):
        before=perf_counter()
        length=32 if is_query else 180
        batch=tokenizer(texts,padding='max_length' if is_query else 'longest',truncation=True,max_length=length-1,return_tensors='pt')
        def insert(seq,marker):
            return torch.cat([seq[:,:1],torch.full_like(seq[:,:1],marker),seq[:,1:]],1)
        ids=insert(batch.input_ids,qmarker if is_query else dmarker)
        attention=insert(batch.attention_mask,1)
        pad=ids==tokenizer.pad_token_id
        valid=~pad
        if is_query:
            ids[pad]=tokenizer.mask_token_id
            valid=torch.ones_like(valid)
            cost['expansion_tokens']+=int(pad.sum())
        else:
            valid &= ~torch.isin(ids,torch.tensor(sorted(punctuation)))
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            out=linear(encoder(ids.cuda(),attention_mask=attention.cuda()).last_hidden_state)
        vectors=F.normalize(out.float(),dim=-1)*valid.cuda()[:,:,None]
        result=vectors.half().cpu().numpy()
        cost['inputs']+=len(texts)
        cost['forwards']+=1
        cost['input_tokens']+=int(attention.sum())
        cost['padded_tokens']+=ids.numel()
        cost['seconds']+=perf_counter()-before
        return result
    loading=perf_counter()-started
    for domain in DOMAINS:
        chosen=[r for r in raw['rows'] if r['domain']==domain]
        folder=work/domain
        folder.mkdir(exist_ok=True)
        destination=folder/'bank.json.gz'
        if destination.exists():
            prior=load(destination)
            assert digest(prior['rows'])==prior['sha256'] and prior['input_sha256']==lock['input_sha256']
            continue
        docs=sorted({doc for r in chosen for doc in r['docs']})
        wanted=set(docs)
        source=corpus_root/domain/'documents.jsonl'
        assert file_sha(source)==lock['source_corpora'][domain]
        contents={}
        for line in source.open(encoding='utf8'):
            item=json.loads(line)
            if item['id'] in wanted:
                assert item['id'] not in contents
                contents[item['id']]=item['content']
        assert contents.keys()==wanted
        # The encoder cache contains document-only representations for this candidate union.
        index={d:i for i,d in enumerate(docs)}
        sig=digest([lock['input_sha256'],lock['model_sha256'],domain,docs,'doc-180-fp16-v1'])
        check=folder/'progress.json'
        vector_file=folder/'tokens.npy'
        if check.exists():
            state=json.loads(check.read_text())
            assert state['signature']==sig
            matrix=np.lib.format.open_memmap(vector_file,mode='r+')
        else:
            assert not vector_file.exists()
            matrix=np.lib.format.open_memmap(vector_file,mode='w+',dtype=np.float16,shape=(len(docs),180,128))
            state=dict(done=0,signature=sig,cost=counts())
            check.write_text(json.dumps(state))
        assert matrix.shape==(len(docs),180,128) and matrix.dtype==np.float16
        order=sorted(range(len(docs)),key=lambda i:(len(contents[docs[i]]),i))
        torch.cuda.reset_peak_memory_stats()
        for offset in range(state['done'],len(order),16):
            selection=order[offset:offset+16]
            vectors=encode([contents[docs[i]] for i in selection],False,state['cost'])
            matrix[selection]=0
            matrix[selection,:vectors.shape[1]]=vectors
            state['done']+=len(selection)
            if state['done']%256==0 or state['done']==len(order):
                matrix.flush()
                tmp=check.with_suffix('.tmp')
                tmp.write_text(json.dumps(state))
                tmp.replace(check)
        del contents
        query_cost=counts()
        results=[]
        match_seconds=0.
        for r in chosen:
            q=torch.from_numpy(encode([r['query']],True,query_cost)[0]).cuda().float()
            ds=torch.from_numpy(matrix[[index[d] for d in r['docs']]]).cuda().float()
            mask=ds.abs().sum(-1)>0
            assert mask.any(1).all()
            tick=perf_counter()
            sim=q @ ds.transpose(1,2)
            maximum=sim.masked_fill(~mask[:,None,:],-torch.inf).amax(2).sum(1)
            centroid=F.normalize(ds.sum(1)/mask.sum(1)[:,None],dim=-1)@F.normalize(q.mean(0),dim=0)
            torch.cuda.synchronize()
            match_seconds+=perf_counter()-tick
            if not results:
                # Different accumulation paths independently check both scores on three real documents.
                for j in range(3):
                    d=ds[j,mask[j]].double()
                    qq=q.double()
                    a=sum((d@token).max() for token in qq)
                    b=F.cosine_similarity(d.mean(0),qq.mean(0),dim=0)
                    assert abs(float(maximum[j])-float(a))<1e-4 and abs(float(centroid[j])-float(b))<1e-5
            results.append(dict(domain=domain,qid=r['qid'],docs=r['docs'],maxsim=maximum.tolist(),centroid=centroid.tolist()))
        assert len(results)==lock['populations'][domain]['queries']
        packet=dict(rows=results,sha256=digest(results),input_sha256=lock['input_sha256'],model_sha256=lock['model_sha256']['model.safetensors'],
                    source_sha256=lock['source_corpora'][domain],doc_cost=state['cost'],query_cost=query_cost,
                    match_seconds=match_seconds,shared_loading_seconds=loading,cache_bytes=vector_file.stat().st_size,
                    gpu=torch.cuda.get_device_name(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        save(destination,packet)
        print('Native token scoring complete',domain,len(results),'queries',len(docs),'candidate documents',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','score'))
    cli.add_argument('--work',type=Path,default=Path('D:/RETECO/experiments/colbert-token-native-20261203'))
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--corpus-root',type=Path)
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args=cli.parse_args()
    if args.stage=='prepare':
        prepare(args.root,args.work,args.public)
    else:
        score(args.work,args.corpus_root or args.root/'data/track1_tempo')
