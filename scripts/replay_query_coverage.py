"""Merge, freeze and assess the registered query-data/budget comparison."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from fuse_scores import norm
from query_seed_statistics import joint_effect
from replay_query_fusion_objectives import digest, read, write


SEEDS=(431,432,433)
CASES=('small_e8','small_e24','large_e8','large_e24')
METRICS=('ndcg10','recall100','recall1000','positive100','step100')
PAIRS=(('large_e8','small_e8'),('large_e24','small_e24'),
       ('small_e24','small_e8'),('large_e24','large_e8'))
CELLS=('ce','score_only','candidate_only','joint')


def merge(args):
    args.output.mkdir(parents=True,exist_ok=False)
    meta=None;frozen=None;profiles={};fits=[];replays=[]
    for seed in SEEDS:
        folder=args.experiment/f'seed{seed}';current=read(folder/'summary.json')
        if current['seed']!=seed:raise ValueError('Training seed differs')
        original=np.load(folder/'vectors-frozen.npy')
        if meta is None:
            meta=current;frozen=original;os.link(folder/'vectors-frozen.npy',args.output/'vectors-frozen.npy')
            profiles['frozen']=current['query_profiles']['frozen']
        elif any(current[k]!=meta[k] for k in ('query_sha256','fit_sha256','reference_fit_sha256','queries')) or not np.array_equal(original,frozen):
            raise ValueError('Coverage seed manifests or frozen encodings differ')
        for case in CASES:
            name=f'{case}_s{seed}';os.link(folder/f'vectors-{case}.npy',args.output/f'vectors-{name}.npy')
            profiles[name]=current['query_profiles'][case]
        for fold in ('0','1','transfer'):
            group={f['data_case']:f for f in current['fits'] if f['fold']==fold}
            if set(group)!=set(('small','large')):raise ValueError('Missing paired data trajectory')
            for epoch in ('8','24'):
                a,b=(group[c]['snapshots'][epoch] for c in ('small','large'))
                for field in ('updates','model_inputs','forward_batches','exposure_by_domain','domain_weights',
                              'template_plan_sha256','initial_adapter_sha256'):
                    if a[field]!=b[field]:raise ValueError('Data arms differ in matched exposure: '+field)
            for case,fit in group.items():
                for field in ('updates','model_inputs','forward_batches'):
                    if fit['snapshots']['24'][field]!=3*fit['snapshots']['8'][field]:raise ValueError('Budget is not exactly threefold')
            replays.append({'seed':seed,'fold':fold,**group['small']['snapshots']['8']['legacy_replay']})
        fits.extend(current['fits'])
    arms=['frozen',*[f'{case}_s{seed}' for case in CASES for seed in SEEDS]]
    output={k:meta[k] for k in ('queries','query_sha256','fit_sha256','reference_fit_sha256','gpu','query_dtype','document_space')}
    output.update(arms=arms,query_profiles=profiles,fits=fits,legacy_replays=replays,
                  frozen_vectors_bitwise_equal=True,seeds=SEEDS,cases=CASES,
                  protocol_commit='069c56cce6d1f8c48d4dcc2c84b405464171d896',
                  extra_contrasts=[(f'{a}_s{s}',f'{b}_s{s}') for a,b in PAIRS for s in SEEDS])
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('Merged',len(fits),'trajectories and',len(replays),'legacy replay audits',flush=True)


def merge_confirmation(args):
    args.output.mkdir(parents=True,exist_ok=False)
    original=read(args.experiment/'merged-vectors/summary.json');first=None;frozen=None;profiles={};hashes={}
    for seed in SEEDS:
        folder=args.confirmation/f'encoded-seed{seed}';meta=read(folder/'summary.json')
        q0=np.load(folder/'vectors-frozen.npy')
        if first is None:
            first=meta;frozen=q0;os.link(folder/'vectors-frozen.npy',args.output/'vectors-frozen.npy')
            profiles['frozen']=meta['query_profiles']['frozen']
        elif meta['queries']!=first['queries'] or meta['query_sha256']!=first['query_sha256'] or not np.array_equal(q0,frozen):
            raise ValueError('Confirmation queries or frozen vectors differ between seeds')
        training=read(args.experiment/f'seed{seed}/summary.json')
        for case in CASES:
            data,epoch=case.split('_e');fit=next(f for f in training['fits'] if f['data_case']==data and f['fold']=='transfer')
            expected=fit['snapshots'][epoch]['adapter_sha256']
            if meta['checkpoint_sha256'][case]!=expected:raise ValueError('Confirmation used an unregistered checkpoint')
            name=f'{case}_s{seed}';os.link(folder/f'vectors-{case}.npy',args.output/f'vectors-{name}.npy')
            profiles[name]=[meta['query_profiles'][case]|{'fold':'transfer','virtual_epochs':int(epoch),'adapter_sha256':expected}]
            hashes[name]=expected
    output={'queries':first['queries'],'query_sha256':first['query_sha256'],'fit_sha256':original['fit_sha256'],
            'reference_fit_sha256':original['reference_fit_sha256'],'arms':['frozen',*[f'{c}_s{s}' for c in CASES for s in SEEDS]],
            'query_profiles':profiles,'fits':[],'new_training_trajectories':0,'checkpoint_sha256':hashes,
            'gpu':first['gpu'],'query_dtype':first['query_dtype'],'document_space':'original fixed mxbai embeddings',
            'seeds':SEEDS,'cases':CASES,'role':'reserved fresh confirmation; checkpoints frozen before query selection',
            'extra_contrasts':[(f'{a}_s{s}',f'{b}_s{s}') for a,b in PAIRS for s in SEEDS]}
    (args.output/'summary.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('Merged fresh confirmation vectors',len(first['queries']),flush=True)


def panel(rows,gold,steps):
    from eval_step_query_adapter import row_scores
    scores={m:defaultdict(lambda:defaultdict(list)) for m in METRICS}
    effects={m:defaultdict(lambda:defaultdict(lambda:defaultdict(list))) for m in METRICS}
    pairs=[*PAIRS,*[(case,'frozen') for case in CASES]]
    for row in rows:
        domain,qid=row['domain'],row['qid'];labels=gold[domain,qid]
        support=list(steps.get((domain,qid),{}).values()) if steps is not None else [{d} for d in labels]
        values={}
        for case in ('frozen',*CASES):
            values[case]={m:[] for m in METRICS}
            for seed in SEEDS:
                arm='frozen' if case=='frozen' else f'{case}_s{seed}'
                measured=row_scores(row['rankings'][arm],labels,support)
                for m in METRICS:values[case][m].append(measured[m])
        source=qid.rsplit('_',1)[0] if steps is not None else qid
        for metric in METRICS:
            if values['frozen'][metric][0] is None:continue
            for case in values:scores[metric][case][domain].append(values[case][metric])
            for a,b in pairs:
                effects[metric][a+'_vs_'+b][domain][source].append(np.asarray(values[a][metric])-values[b][metric])
            interaction=(np.asarray(values['large_e24'][metric])-values['small_e24'][metric]
                         -np.asarray(values['large_e8'][metric])+values['small_e8'][metric])
            effects[metric]['data_by_budget_interaction'][domain][source].append(interaction)
    result={}
    for metric,models in scores.items():
        result[metric]={}
        for case,groups in models.items():
            vector=np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0)
            result[metric][case]={'mean':float(vector.mean()),'per_seed':vector.tolist(),'seed_sd':float(vector.std(ddof=1)),
                                  'queries':sum(len(v) for v in groups.values()),'domains_or_hops':len(groups)}
    return {'queries':len(rows),'scores':result,
            'effects':{m:{name:joint_effect(v) for name,v in groups.items()} for m,groups in effects.items()}}


def grade(args):
    from check_head_release import label_bank
    from coverage_cf_bound import read_steps
    bank=read(args.ranks)
    if digest(bank['rows'])!=bank['rank_sha256']:raise ValueError('Coverage prediction matrix changed')
    native=[r for r in bank['rows'] if r['dataset']=='reteco'];panels={}
    if native:
        gold=label_bank(native,args.data,None,'reteco')
        step_bank={d:read_steps(args.data/d/'qrels_steps_train.txt') for d in {r['domain'] for r in native}}
        steps={(r['domain'],r['qid']):step_bank[r['domain']].get(r['qid'],{}) for r in native}
        panels={str(n):panel([r for r in native if r['size']==n],gold,steps) for n in (450,242,191)}
    for dataset in ('musique','multihop_news'):
        rows=[r for r in bank['rows'] if r['dataset']==dataset]
        panels[dataset]=panel(rows,label_bank(rows,None,args.external,dataset),None)
    def change(name,metric):return panels[name]['effects'][metric]['large_e8_vs_small_e8']['point']
    checks=({'242_ndcg_at_least_0.002':change('242','ndcg10')>=.002,
            '242_recall100_nonnegative':change('242','recall100')>=0,
            '191_ndcg_no_worse_than_minus_0.002':change('191','ndcg10')>=-.002,
            '191_recall100_no_worse_than_minus_0.005':change('191','recall100')>=-.005,
            'musique_ndcg_no_worse_than_minus_0.005':change('musique','ndcg10')>=-.005,
            'musique_recall100_no_worse_than_minus_0.010':change('musique','recall100')>=-.01,
            'news_ndcg_no_worse_than_minus_0.010':change('multihop_news','ndcg10')>=-.01} if args.role=='development' else {})
    output={k:v for k,v in bank.items() if k!='rows'}|{'panels':panels,
            'assessment_role':('previously assessed native and external development panels' if args.role=='development' else
                               'reserved fresh external confirmation; all cases fixed before grading'),
            'confirmation_gate':({'passed':all(checks.values()),'checks':checks,
                                 'primary':'large_e8 versus small_e8; no best budget or seed selection'} if args.role=='development' else None),
            'uncertainty':'Pointwise joint global-seed/source-cluster bootstrap within fixed domains/hops; 10000 draws.'}
    write(args.output,output)
    print(json.dumps({'scores':{p:{m:{c:round(v['mean'],6) for c,v in d['scores'][m].items()}
                                    for m in ('ndcg10','recall100')} for p,d in panels.items()},
                      'confirmation_gate':output['confirmation_gate']},indent=2),flush=True)


def fusion_rank(args):
    source,cache=read(args.inputs),read(args.ce_cache)
    if digest(source['rows'])!=source['input_sha256'] or digest(cache['rows'])!=cache['row_sha256'] or source['query_sha256']!=cache['query_sha256']:
        raise ValueError('Fusion input/CE cache changed')
    scored={(r['dataset'],r['qid']):r for r in cache['rows']};rows=[]
    for row in source['rows']:
        ce=scored[row['dataset'],row['qid']]
        if set(ce['docs'])!=set(row['docs']) or ce['query_sha256']!=digest(row['query']):raise ValueError('Fusion texts or documents changed')
        book=dict(zip(ce['docs'],ce['documents']))
        dense={name:dict(zip(row['docs'],values)) for name,values in row['dense_scores'].items()}
        ranks={};cost={}
        def cell(pool,score,name,inputs):
            docs=row['candidate_sets'][pool];logits=np.array([book[d]['score'] for d in docs])
            value=logits if score is None else norm([dense[score][d] for d in docs],'z')+norm(logits,'z')
            order=np.argsort(-value) if score is None else sorted(range(len(docs)),key=lambda i:-value[i])
            ranks[name]=[docs[i] for i in order]
            lengths=[x for d in docs for x in book[d]['window_input_lengths']]
            cost[name]={'query_model_inputs':inputs,'ce_documents':len(docs),'ce_model_inputs':len(lengths),
                        'ce_forward_batches':(len(lengths)+31)//32,'ce_input_tokens':sum(lengths),
                        'ce_padded_tokens':sum(max(lengths[i:i+32])*len(lengths[i:i+32]) for i in range(0,len(lengths),32))}
        cell('frozen','frozen','frozen',1);cell('frozen',None,'frozen_ce',1)
        for case in CASES:
            for seed in SEEDS:
                arm=f'{case}_s{seed}'
                cell(arm,None,arm+'__ce',1);cell('frozen',arm,arm+'__score_only',2)
                cell(arm,'frozen',arm+'__candidate_only',2);cell(arm,arm,arm+'__joint',1)
        rows.append({k:row[k] for k in ('dataset','domain','qid')}|{'rankings':ranks,'logical_cost':cost})
    write(args.output,{'rows':rows,'rank_sha256':digest(rows),'query_sha256':source['query_sha256'],
                       'ce_row_sha256':cache['row_sha256'],'model_sha256':cache['model_sha256'],'recipe':cache['recipe'],
                       'shared_cache_cost':{'new':cache['new_cost'],'inherited':cache['inherited_cache']},
                       'family':'frozen paper dense+canonical BGE equal-z; official competition system is separate'})
    print('Frozen coverage fusion rankings',len(rows),digest(rows),flush=True)


def fusion_grade(args):
    from check_head_release import label_bank
    from ir_metrics import ndcg_at_k
    bank=read(args.ranks)
    if digest(bank['rows'])!=bank['rank_sha256']:raise ValueError('Fused coverage predictions changed')
    panels={}
    for dataset in ('musique','multihop_news'):
        rows=[r for r in bank['rows'] if r['dataset']==dataset];gold=label_bank(rows,None,args.external,dataset)
        scores=defaultdict(lambda:defaultdict(list));effects=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
        logical=defaultdict(lambda:defaultdict(list))
        for row in rows:
            domain,qid=row['domain'],row['qid'];labels=gold[domain,qid];values={}
            for key in ('frozen','frozen_ce',*[c+'__'+cell for c in CASES for cell in CELLS]):
                values[key]=np.array([ndcg_at_k(row['rankings'][key if key.startswith('frozen') else key.replace('__',f'_s{s}__',1)],labels,10) for s in SEEDS])
                scores[key][domain].append(values[key])
            for case in CASES:
                for cell in CELLS:
                    ref='frozen_ce' if cell=='ce' else 'frozen'
                    effects[case+'__'+cell+'_vs_'+ref][domain][qid].append(values[case+'__'+cell]-values[ref])
            for a,b in PAIRS:
                for cell in CELLS:effects[a+'__'+cell+'_vs_'+b+'__'+cell][domain][qid].append(values[a+'__'+cell]-values[b+'__'+cell])
            for arm,cost in row['logical_cost'].items():
                for metric,value in cost.items():logical[arm][metric].append(value)
        result={}
        for name,groups in scores.items():
            vector=np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0)
            result[name]={'mean':float(vector.mean()),'per_seed':vector.tolist(),'seed_sd':float(vector.std(ddof=1))}
        panels[dataset]={'queries':len(rows),'scores':result,'effects':{k:joint_effect(v) for k,v in effects.items()},
                          'logical_cost_per_query':{a:{m:float(np.mean(v)) for m,v in metrics.items()} for a,metrics in logical.items()}}
    write(args.output,{k:v for k,v in bank.items() if k!='rows'}|{'panels':panels,
                       'role':('assessed development transfer; not official-dev' if args.role=='development' else
                               'reserved fresh transfer confirmation; all predictions fixed before grading')})
    print(json.dumps({d:{k:v['mean'] for k,v in p['scores'].items() if k=='frozen' or k.endswith('__joint')}
                      for d,p in panels.items()},indent=2),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__);subs=cli.add_subparsers(dest='command',required=True)
    m=subs.add_parser('merge');m.add_argument('--experiment',type=Path,required=True)
    k=subs.add_parser('merge-confirmation');k.add_argument('--experiment',type=Path,required=True);k.add_argument('--confirmation',type=Path,required=True)
    g=subs.add_parser('grade');g.add_argument('--ranks',type=Path,required=True);g.add_argument('--data',type=Path,required=True);g.add_argument('--external',type=Path,required=True);g.add_argument('--role',choices=('development','confirmation'),default='development')
    f=subs.add_parser('fusion-rank');f.add_argument('--inputs',type=Path,required=True);f.add_argument('--ce-cache',type=Path,required=True)
    h=subs.add_parser('fusion-grade');h.add_argument('--ranks',type=Path,required=True);h.add_argument('--external',type=Path,required=True);h.add_argument('--role',choices=('development','confirmation'),default='development')
    for p in (m,k,g,f,h):p.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():cli.error('Use a fresh output')
    {'merge':merge,'merge-confirmation':merge_confirmation,'grade':grade,'fusion-rank':fusion_rank,'fusion-grade':fusion_grade}[args.command](args)


if __name__=='__main__':main()
