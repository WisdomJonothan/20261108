"""Run fixed native training, equal-budget scoring and prediction freezing; no grading."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import psutil

from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from score_query_fusion_ce import digest


SCRIPTS = Path(__file__).resolve().parent


def training_command(folder, base):
    return [sys.executable,'-u',str(SCRIPTS/'train_ce.py'),'--model',str(base),'--domains',*DOMAINS,
        '--loss','possum','--sampler','uniform','--q-mode','title','--q-cap-words','64',
        '--win','250','--stride','192','--window-mode','max','--max-windows','3','--max-len','320',
        '--pool-chunk','32','--freeze-layers','8','--epochs','1','--lr','1.5e-5','--warmup-frac','.08',
        '--seed','17','--val-qids',str(folder/'empty-validation.json'),'--tag','crossfit','--fixed-bf16-snapshot']


def freeze(public, folder, fold, plan, training, base_sha):
    prep = json.loads((public/f'native_crossfit_fold{fold}_preparation_20261203.json').read_text())
    assert prep['assignment_sha256']==plan['sha256']
    inputs = load(folder/'held-inputs.private.json.gz')
    raw = load(folder/'held-retrieval.json.gz')
    assert prep['held_retrieval_sha256']==raw['sha256']==digest(raw['rows'])
    assert prep['held_input_sha256']==inputs['input_sha256']==digest(inputs['rows'])
    expected = {(r['domain'],r['qid']) for r in plan['rows'] if r['fold']==fold}
    arms = [load(folder/(arm+'-scores.json.gz')) for arm in ('zero','tuned')]
    zero,tuned = arms
    snapshot = json.loads((training/'epoch1-trainable.json').read_text())
    assert zero['model_sha256']==base_sha==snapshot['base_sha256']
    assert tuned['model_sha256']==snapshot['full_state_sha256']
    assert tuned['crossfit_snapshot']['snapshot_sha256']==snapshot['snapshot_sha256']
    assert zero['recipe']==tuned['recipe']
    for arm in arms:
        assert arm['row_sha256']==digest(arm['rows'])
        assert arm['input_sha256']==inputs['input_sha256'] and arm['query_sha256']==inputs['query_sha256']
    ranks = []
    for src,a,b in zip(raw['rows'],zero['rows'],tuned['rows'],strict=True):
        assert (src['domain'],src['qid'],src['docs'])==(a['domain'],a['qid'],a['docs'])==(b['domain'],b['qid'],b['docs'])
        assert all(x['window_input_lengths']==y['window_input_lengths'] for x,y in zip(a['documents'],b['documents'],strict=True))
        docs = src['docs']
        assert len(docs)==len(set(docs))==100
        def z(values):
            values = np.array(values,dtype=float)
            return (values-values.mean())/values.std() if values.std()>1e-12 else values*0
        dense = z(src['dense'])
        # The archived rank field resolves ties introduced by TREC score rounding.
        assert np.all(np.diff(dense)<=0)
        row_ranks = {}
        for name,score in (('zero',a),('tuned',b)):
            ce = np.array([doc['score'] for doc in score['documents']])
            row_ranks[name+'/ce'] = [docs[i] for i in np.argsort(-ce,kind='stable')]
            row_ranks[name+'/fusion'] = [docs[i] for i in np.argsort(-(dense+z(ce)),kind='stable')]
        ranks.append(dict(domain=src['domain'],qid=src['qid'],fold=fold,dense=docs,ranks=row_ranks))
    assert len(expected)==len(ranks) and expected=={(r['domain'],r['qid']) for r in ranks}
    packet = dict(rows=ranks,sha256=digest(ranks),fold=fold,assignment_sha256=plan['sha256'],snapshot=snapshot,
        raw_retrieval_sha256=raw['sha256'],score_hashes={arm:v['row_sha256'] for arm,v in zip(('zero','tuned'),arms)},
        inference_cost={arm:v['new_cost'] for arm,v in zip(('zero','tuned'),arms)},
        clocks={arm:json.loads((folder/(arm+'-process.json')).read_text()) for arm in ('zero','tuned')},
        scope='All held-out rankings for this fold; inference stage does not read qrels')
    dest = public/f'native_crossfit_fold{fold}_rankings_20261203.json.gz'
    if dest.exists():
        assert load(dest)==packet
    else:
        save(dest,packet)
    for name in ('zero','tuned'):
        score_dest = public/f'native_crossfit_fold{fold}_{name}_scores_20261203.json.gz'
        if score_dest.exists():
            assert file_sha(score_dest)==file_sha(folder/(name+'-scores.json.gz'))
        else:
            # A hard link avoids duplicating the score bank on the same workspace drive.
            try:
                os.link(folder/(name+'-scores.json.gz'),score_dest)
            except OSError:
                shutil.copyfile(folder/(name+'-scores.json.gz'),score_dest)
    shutil.copyfile(training/'train_log.jsonl',public/f'native_crossfit_fold{fold}_training_20261203.jsonl')
    print('Verified and froze fold',fold,len(ranks),flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=SCRIPTS.parent/'results/analysis')
    cli.add_argument('--wait-existing-first-fit',type=int)
    args = cli.parse_args()
    base = args.root/'models/bge-reranker-v2-m3'
    base_sha = file_sha(base/'model.safetensors')
    assert base_sha==json.loads((args.public/'bright_full_pipeline_query_lock_20261202.json').read_text())['zero_ce_sha256']
    work = args.root/'experiments/native-crossfit-20261203'
    plan = json.loads((args.public/'native_crossfit_assignment_20261203.json').read_text())
    assert digest(plan['rows'])==plan['sha256']
    if args.wait_existing_first_fit and psutil.pid_exists(args.wait_existing_first_fit):
        proc = psutil.Process(args.wait_existing_first_fit)
        cmd = ' '.join(proc.cmdline()).replace('\\','/')
        assert 'train_ce.py' in cmd and 'native-crossfit-20261203/fold0/empty-validation.json' in cmd
        print('Waiting for verified existing fold-zero fit',proc.pid,flush=True)
        proc.wait()
    for fold in range(3):
        folder = work/f'fold{fold}'
        training = folder/'results/ce_ft/crossfit'
        log = training/'train_log.jsonl'
        snapshot = training/'epoch1-trainable.safetensors'
        prep = json.loads((args.public/f'native_crossfit_fold{fold}_preparation_20261203.json').read_text())
        assert prep['assignment_sha256']==plan['sha256']
        env = dict(os.environ,RETEco_ROOT=str(folder),OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        events = [json.loads(s) for s in log.read_text(encoding='utf8').splitlines()] if log.exists() else []
        if not events:
            subprocess.run(training_command(folder,base),env=env,check=True)
            events = [json.loads(s) for s in log.read_text(encoding='utf8').splitlines()]
        assert events[-1]['event']=='fixed_epoch_complete' and snapshot.is_file(), 'Fit ended without a verified checkpoint; review preserved log'
        assert events[-1]['groups']==sum(v['stats']['queries'] for v in prep['fit'].values())
        assert file_sha(snapshot)==json.loads(snapshot.with_suffix('.json').read_text())['snapshot_sha256']
        for arm in ('zero','tuned'):
            output = folder/(arm+'-scores.json.gz')
            clock = folder/(arm+'-process.json')
            if output.exists() and clock.exists():
                continue
            assert not output.exists(), 'An existing complete bank is missing its process clock'
            argv = [sys.executable,'-u',str(SCRIPTS/'score_query_fusion_ce.py'),'--inputs',str(folder/'held-inputs.private.json.gz'),
                '--data-root',str(args.root/'data/track1_tempo'),'--model',str(base),'--output',str(output),
                '--checkpoint',str(folder/(arm+'-progress.private.json.gz')),'--gpu-fraction','.55',
                '--retain-window-scores','--stream-domains']
            if arm=='tuned':
                argv += ['--trainable-snapshot',str(snapshot)]
            start = perf_counter()
            result = subprocess.run(argv,env=env)
            elapsed = perf_counter()-start
            with (folder/(arm+'-attempts.jsonl')).open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(wall_seconds=elapsed,exit_code=result.returncode))+'\n')
            result.check_returncode()
            clock.write_text(json.dumps(dict(successful_process_seconds=elapsed,
                attempts=[json.loads(s) for s in (folder/(arm+'-attempts.jsonl')).read_text().splitlines()]),indent=2)+'\n')
        freeze(args.public,folder,fold,plan,training,base_sha)


if __name__=='__main__':
    main()
