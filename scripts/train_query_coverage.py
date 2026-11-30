"""Match domain exposures and updates while varying official fitting coverage."""

import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

from train_step_query_adapter import (HELD, PREFIX, adapter_state, digest_file, install_adapters,
                                     load_adapter, per_query_loss, query_vectors, reset_adapters)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def state_digest(state):
    return hashlib.sha256(b''.join(state[k].float().numpy().tobytes() for k in sorted(state))).hexdigest()


def exposure_plan(rows, fold, seed, case, epochs=24):
    held=HELD[int(fold)] if fold!='transfer' else ()
    anchor=[i for i,r in enumerate(rows[:450]) if r['domain'] not in held]
    counts=Counter(rows[i]['domain'] for i in anchor)
    weights={d:len(anchor)/len(counts)/n for d,n in counts.items()}
    available=defaultdict(list)
    for i,r in enumerate(rows if case=='large' else rows[:450]):
        if r['domain'] not in held:available[r['domain']].append(i)
    pools={d:deque() for d in available}
    domain_rng={d:random.Random(int(hashlib.sha256(f'{seed}/coverage/{d}'.encode()).hexdigest()[:16],16))
                for d in available}
    generator=random.Random(seed);plan=[]
    for epoch in range(1,epochs+1):
        order=anchor.copy();generator.shuffle(order)
        for start in range(0,len(order),16):
            template=order[start:start+16];actual=[]
            for i in template:
                domain=rows[i]['domain']
                if case=='small':actual.append(i);continue
                if not pools[domain]:
                    choices=available[domain].copy();domain_rng[domain].shuffle(choices);pools[domain].extend(choices)
                actual.append(pools[domain].popleft())
            if [rows[i]['domain'] for i in template]!=[rows[i]['domain'] for i in actual]:
                raise ValueError('Coverage matching changed domain exposure')
            plan.append({'epoch':epoch,'template':template,'indices':actual})
    return plan,weights,available,anchor


def compare_reference(state,profile,path):
    import torch
    original=torch.load(path,map_location='cpu',weights_only=True)
    previous=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    fields=('updates','model_inputs','forward_batches','input_tokens','padded_tokens','initial_adapter_sha256')
    checks={k:profile[k]==previous[k] for k in fields}
    if not all(checks.values()):raise ValueError('450 replay budgets differ: '+str(checks))
    if set(state)!=set(original):raise ValueError('450 replay parameter keys differ')
    errors=[(state[k].float()-original[k].float()).abs() for k in state]
    return {'budget_checks':checks,'bitwise_equal':all(torch.equal(state[k],original[k]) for k in state),
            'max_absolute_parameter_error':max(float(x.max()) for x in errors),
            'reference_checkpoint_sha256':digest_file(path),'state_sha256':state_digest(state),
            'reference_state_sha256':state_digest(original)}


def fit(args,model,tokenizer,paths,metadata,arrays,tokens,case,fold):
    import torch
    plan,weights,available,anchor=exposure_plan(metadata['fit_rows'],fold,args.seed,case)
    initial=reset_adapters(paths,args.seed)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=1e-4,weight_decay=.01)
    model.train();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=perf_counter()
    inputs_count=tokens_count=padded_count=forwards=updates=0;loss_sum=0.;seen=set();domains=Counter();snapshots={}
    template_rows=[];effective_rows=[]
    for number,item in enumerate(plan):
        indices=item['indices'];epoch=item['epoch'];optimizer.zero_grad(set_to_none=True)
        for start in range(0,len(indices),2):
            batch=indices[start:start+2]
            encoded=tokenizer.pad([tokens[i] for i in batch],padding=True,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):hidden=model(**encoded).last_hidden_state
            mask=encoded.attention_mask[:,:,None]
            vector=(hidden.float()*mask).sum(dim=1)/mask.sum(dim=1)
            vector=torch.nn.functional.normalize(vector,dim=-1)
            docs=torch.from_numpy(np.asarray(arrays['vectors'][batch])).to('cuda')
            logits=20*torch.bmm(docs,vector[:,:,None]).squeeze(-1)
            gold=torch.from_numpy(np.asarray(arrays['positives'][batch])).to('cuda')
            steps=torch.from_numpy(np.asarray(arrays['steps'][batch])).to('cuda')
            reference=torch.from_numpy(arrays['baseline_logits'][batch]).to('cuda')
            domain_weight=torch.tensor([weights[metadata['fit_rows'][i]['domain']] for i in batch],device='cuda')
            per_query=per_query_loss(logits,gold,steps,'kl_guard',reference)
            loss=(per_query*domain_weight).sum()/len(indices);loss.backward()
            loss_sum+=float(loss.detach());forwards+=1
            tokens_count+=int(encoded.attention_mask.sum());padded_count+=encoded.input_ids.numel()
        torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step();updates+=1
        inputs_count+=len(indices);seen.update(indices)
        domains.update(metadata['fit_rows'][i]['domain'] for i in indices)
        template_rows.append(item['template']);effective_rows.append(indices)
        last=number+1==len(plan) or plan[number+1]['epoch']!=epoch
        if last:
            torch.cuda.synchronize();elapsed=perf_counter()-started
            print('Coverage fit',case,fold,'virtual epoch',epoch,'updates',updates,'seconds',round(elapsed,1),flush=True)
            if epoch in (8,24):
                state=adapter_state(paths);file=args.output/f'{case}-{fold}-e{epoch}.pt';torch.save(state,file)
                profile={'data_case':case,'objective':'kl_guard','fold':fold,'seed':args.seed,'virtual_epochs':epoch,
                         'fit_questions_available':sum(map(len,available.values())),'reference_questions':len(anchor),
                         'updates':updates,'model_inputs':inputs_count,'forward_batches':forwards,
                         'input_tokens':tokens_count,'padded_tokens':padded_count,'seconds':elapsed,
                         'unique_questions_seen':len(seen),'exposure_by_domain':dict(domains),
                         'unique_questions_by_domain':dict(Counter(metadata['fit_rows'][i]['domain'] for i in seen)),
                         'domain_weights':weights,'initial_adapter_sha256':initial,'adapter_sha256':digest_file(file),
                         'template_plan_sha256':digest(template_rows),'effective_plan_sha256':digest(effective_rows),
                         'trainable_parameters':sum(p.numel() for p in parameters),
                         'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
                         'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
                         'average_microbatch_loss':loss_sum/forwards}
                if epoch==8 and len(seen)!=sum(map(len,available.values())):
                    raise ValueError('Matched-budget checkpoint did not cover its declared fitting pool')
                if case=='small' and epoch==8:
                    profile['legacy_replay']=compare_reference(state,profile,args.reference/f'results-s{args.seed}'/f'kl_guard-{fold}.pt')
                snapshots[str(epoch)]=profile
                file.with_suffix('.json').write_text(json.dumps(profile,indent=2)+'\n',encoding='utf-8')
    return {'data_case':case,'fold':fold,'seed':args.seed,'snapshots':snapshots,
            'seconds':snapshots['24']['seconds'],'model_inputs':snapshots['24']['model_inputs']}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','model','reference','output'):cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--seed',type=int,required=True);cli.add_argument('--gpu-fraction',type=float,default=.2)
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    with gzip.open(args.prepared/'prepared.json.gz','rt',encoding='utf-8') as stream:metadata=json.load(stream)
    if digest(metadata['fit_rows'])!=metadata['fit_sha256'] or digest_file(args.prepared/'fitting-vectors.npz')!=metadata['vectors_sha256']:
        raise ValueError('Expanded fitting inputs changed')
    if len(metadata['fit_rows'])!=1210 or digest(metadata['fit_rows'][:450])!=metadata['reference_fit_sha256']:
        raise ValueError('450-prefix or expanded fitting population differs')
    with np.load(args.prepared/'fitting-vectors.npz',allow_pickle=False) as archive:
        arrays={k:archive[k] for k in ('vectors','positives','steps')}
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    model=AutoModel.from_pretrained(args.model,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True);paths=install_adapters(model);reset_adapters(paths,args.seed)
    fitting=[tokenizer(PREFIX+r['query'],truncation=True,max_length=512) for r in metadata['fit_rows']]
    evaluation=[tokenizer(PREFIX+r['query'],truncation=True,max_length=512) for r in metadata['queries']]
    frozen,base_profile=query_vectors(model,tokenizer,evaluation,list(range(len(evaluation))))
    legacy=Path(args.reference/f'results-s{args.seed}')
    old=json.loads((legacy/'summary.json').read_text(encoding='utf-8'))
    if (old['fit_sha256']!=metadata['reference_fit_sha256'] or old['query_sha256']!=metadata['query_sha256'] or
            not np.array_equal(frozen,np.load(legacy/'vectors-frozen.npy'))):
        raise ValueError('Frozen encoding or original fitting population does not replay')
    np.save(args.output/'vectors-frozen.npy',frozen)
    lookup={(r['domain'],r['qid']):i for i,r in enumerate(metadata['queries']) if r['dataset']=='reteco'}
    extra=[i for i,r in enumerate(metadata['fit_rows']) if (r['domain'],r['qid']) not in lookup]
    extra_vectors,extra_profile=query_vectors(model,tokenizer,fitting,extra)
    missing={i:v for i,v in zip(extra,extra_vectors)}
    fit_baseline=np.stack([frozen[lookup[r['domain'],r['qid']]] if (r['domain'],r['qid']) in lookup else missing[i]
                           for i,r in enumerate(metadata['fit_rows'])])
    arrays['baseline_logits']=np.concatenate([20*np.einsum('qnd,qd->qn',arrays['vectors'][:450],fit_baseline[:450]),
                                               20*np.einsum('qnd,qd->qn',arrays['vectors'][450:],fit_baseline[450:])])
    fits=[];profiles={'frozen':base_profile}
    for case in ('small','large'):
        banks={e:np.zeros_like(frozen) for e in (8,24)};assigned=np.zeros(len(frozen),dtype=bool)
        for epoch in (8,24):profiles[f'{case}_e{epoch}']=[]
        for fold in ('0','1','transfer'):
            record=fit(args,model,tokenizer,paths,metadata,arrays,fitting,case,fold);fits.append(record)
            selected=[i for i,r in enumerate(metadata['queries']) if
                      (fold=='transfer' and r['dataset']!='reteco') or
                      (fold!='transfer' and r['dataset']=='reteco' and r['domain'] in HELD[int(fold)])]
            for epoch in (8,24):
                checkpoint=args.output/f'{case}-{fold}-e{epoch}.pt'
                load_adapter(paths,torch.load(checkpoint,map_location='cpu',weights_only=True))
                values,cost=query_vectors(model,tokenizer,evaluation,selected);banks[epoch][selected]=values
                profiles[f'{case}_e{epoch}'].append(cost|{'fold':fold,'virtual_epochs':epoch,'adapter_sha256':digest_file(checkpoint)})
            assigned[selected]=True
        if not assigned.all():raise ValueError('Incomplete evaluation bank')
        for epoch,bank in banks.items():
            if not np.allclose(np.linalg.norm(bank,axis=1),1,atol=1e-5):raise ValueError('Unnormalized query vectors')
            np.save(args.output/f'vectors-{case}_e{epoch}.npy',bank)
    result={'seed':args.seed,'query_sha256':metadata['query_sha256'],'fit_sha256':metadata['fit_sha256'],
            'reference_fit_sha256':metadata['reference_fit_sha256'],
            'queries':[{k:v for k,v in r.items() if k!='query'} for r in metadata['queries']],
            'fits':fits,'query_profiles':profiles,'extra_fitting_reference_profile':extra_profile,
            'frozen_bitwise_equal_to_archive':True,'arms':list(profiles),
            'gpu':torch.cuda.get_device_name(),'query_dtype':'bfloat16','document_space':'original fixed mxbai embeddings'}
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('All query coverage trajectories completed',args.seed,flush=True)


if __name__=='__main__':main()
