"""Compute the independent tuned Godot CE in query shards with the registered CPU arithmetic."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from conditional_residual_retrieval import load,save
from score_query_fusion_ce import digest


def main(work, model):
    base=work/'scripts/score_query_fusion_ce.py'
    packet=load(work/'ce-inputs.private.json.gz')
    assert digest(packet['rows'])==packet['input_sha256'] and len(packet['rows'])==99
    if (work/'tuned-scores.json.gz').exists():return
    parallel=work/'tuned-parallel'
    parallel.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    fmt='{"wall_seconds":%e,"user_cpu_seconds":%U,"system_cpu_seconds":%S,"peak_rss_kib":%M,"exit_code":%x}'
    def task(n,rows):
        folder=parallel/str(n)
        folder.mkdir(exist_ok=True)
        path=folder/'input.json.gz'
        inp=dict(rows=rows,input_sha256=digest(rows),query_sha256=packet['query_sha256'])
        save(path,inp)
        out=folder/'scores.json.gz';clock=folder/'clock.json'
        if not out.exists():
            args=[sys.executable,'-u',str(base),'--device','cpu','--inputs',str(path),'--model',str(model),
                  '--data-root',str(work/'data'),'--retain-window-scores','--output',str(out),'--checkpoint',str(folder/'progress.json.gz')]
            with (folder/'run.log').open('a',encoding='utf8') as log:
                subprocess.run(['/usr/bin/time','-o',str(clock),'-f',fmt,*args],env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        result=load(out)
        assert result['row_sha256']==digest(result['rows']) and result['input_sha256']==inp['input_sha256']
        assert result['new_cost']['inference_dtype']=='float32' and result['new_cost']['cpu_threads']==4
        assert [r['qid'] for r in result['rows']]==[r['qid'] for r in rows]
        return result,json.loads(clock.read_text())
    started=perf_counter()
    batches=[packet['rows'][i:i+25] for i in range(0,99,25)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(task,n,b) for n,b in enumerate(batches)]
        completed=[j.result() for j in jobs]
    duration=perf_counter()-started
    check,check_clock=task('replication',packet['rows'][:1])
    expected=completed[0][0]['rows'][0]
    assert check['rows'][0]['qid']==expected['qid'] and check['rows'][0]['docs']==expected['docs']
    assert check['rows'][0]['documents']==expected['documents'], 'Independent FP32 replay changed real window scores'
    ranks=[];clocks=[];costs=[]
    for data,clock in completed:
        assert data['model_sha256']==completed[0][0]['model_sha256'] and data['recipe']==completed[0][0]['recipe']
        assert clock['exit_code']==0
        ranks.extend(data['rows']);clocks.append(clock);costs.append(data['new_cost'])
    assert len(ranks)==99 and [r['qid'] for r in ranks]==[r['qid'] for r in packet['rows']]
    reference={k:v for k,v in completed[0][0].items() if k not in ('rows','row_sha256','input_sha256','new_cost')}
    totals={k:sum(r[k] for r in costs) for k in ('model_inputs','forward_batches','input_tokens','padded_tokens','generated_tokens',
                                                'scoring_seconds','loading_seconds','preparation_seconds','total_seconds')}
    totals.update({k:costs[0][k] for k in ('peak_allocated_mib','peak_reserved_mib','gpu','cpu_threads','inference_dtype')})
    for k in ('device','process_cpu_seconds'):
        if k in costs[0]:totals[k]=costs[0][k] if k=='device' else sum(c[k] for c in costs)
    resource=dict(wall_seconds=duration,user_cpu_seconds=sum(c['user_cpu_seconds'] for c in clocks),
                  system_cpu_seconds=sum(c['system_cpu_seconds'] for c in clocks),
                  peak_rss_kib=max(c['peak_rss_kib'] for c in clocks),exit_code=0,parallel_workers=4,threads_per_worker=4,
                  peak_rss_scope='maximum individual worker RSS; sum of four per-worker peaks is a conservative aggregate upper bound',
                  sum_worker_peak_rss_kib=sum(c['peak_rss_kib'] for c in clocks),workers=clocks,
                  replication_query=expected['qid'],replication_cost=check['new_cost'],replication_process=check_clock,
                  total_wall_including_replication=perf_counter()-started)
    reference.update(rows=ranks,row_sha256=digest(ranks),input_sha256=packet['input_sha256'],new_cost=totals,
                     query_sharding=dict(rows_per_worker=list(map(len,batches)),wall_seconds=duration,worker_costs=costs))
    temp=parallel/'merged.json.gz';save(temp,reference)
    # If the original serial worker already completed, preserve it and its clock.
    if (work/'tuned-scores.json.gz').exists():return
    if (work/'tuned-clock.json').exists() or (work/'zero-scores.json.gz').exists():
        print('Sequential tuned arm already started; keep shard measurements in private sidecar',flush=True)
        (parallel/'merged-clock.json').write_text(json.dumps(resource,indent=2)+'\n')
        return
    (work/'tuned-clock.json').write_text(json.dumps(resource,indent=2)+'\n')
    temp.replace(work/'tuned-scores.json.gz')
    print('Tuned CPU scores and timings ready for original independent verifier',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--model',type=Path,required=True)
    a=cli.parse_args();main(a.work,a.model)
