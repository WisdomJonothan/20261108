"""Linux execution-only parallel indexing, leaving the primary encoder intact.

The secondary owns a separate directory and only late alphabetical domains.
Completed caches are atomically published while the primary is still earlier.
A guard domain separates the primary from the assigned work. The initial sweep
uses hsm. A separate law-only sweep can run during hsm, guarded by iota. Checkpointed partials can then be resumed.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from encode_strong_dense_backbone import load, sha, write


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--data-root',type=Path,required=True)
    cli.add_argument('--primary-pid',type=int,required=True)
    cli.add_argument('--gpu',type=int,default=0)
    cli.add_argument('--law-during-hsm',action='store_true',
                     help='Use a new workspace to encode only law before the primary starts iota')
    a=cli.parse_args()
    main_work=a.root/'work'
    prefix='parallel-law' if a.law_during_hsm else 'parallel'
    secondary=a.root/f'{prefix}-work'
    report_path=a.root/f'{prefix}-scheduling.json'
    guard_domain='iota' if a.law_during_hsm else 'hsm'
    guard=main_work/guard_domain
    cmdline=Path(f'/proc/{a.primary_pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert str(a.root) in cmdline and 'encode.py' in cmdline
    packet=load(a.root/'queries.private.json.gz')
    ordered=sorted(packet['source_corpora'])
    domains=['law'] if a.law_during_hsm else [d for d in reversed(ordered) if ordered.index(d)>ordered.index(guard_domain)]
    if a.law_during_hsm and (not (main_work/'hsm').is_dir() or (main_work/'law').exists() or secondary.exists()):
        raise RuntimeError('Law-only worker requires active hsm and untouched law/secondary paths')
    assert all(ordered.index(d)>ordered.index(guard_domain) for d in domains)
    report=dict(domains=domains,gpu=a.gpu,primary_pid=a.primary_pid,
                guard=f'Stop secondary as soon as primary creates {guard_domain}; never stop primary',
                status='preflight',published_complete={},published_partial={})
    if guard.exists():
        report['status']='not_launched_primary_already_reached_guard'
        write(report_path,report)
        return
    samples=[]
    for _ in range(5):
        value=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        memory,util=map(int,value.strip().split(','))
        samples.append(dict(free_mib=memory,utilization_percent=util))
        time.sleep(2)
    report['gpu_preflight']=samples
    if min(r['free_mib'] for r in samples)<7168 or sum(r['utilization_percent'] for r in samples)/len(samples)>60:
        report['status']='not_launched_insufficient_spare_capacity'
        write(report_path,report)
        return
    meminfo={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
    assert meminfo['MemAvailable']>32*1024**3 and shutil.disk_usage('/dev/shm').free>18*1024**3
    secondary.mkdir(exist_ok=True)
    for name in ['queries-2048.npy','queries-512.npy','query-profile-2048.json','query-profile-512.json']:
        target=secondary/name
        if not target.exists():
            os.link(main_work/name,target)
        assert sha(target)==sha(main_work/name)
    runtime=json.loads((main_work/'runtime.json').read_text())
    expected={k:v for k,v in runtime['identity'].items() if k not in ('gpu','torch_version','transformers_version')}
    argv=[sys.executable,'-u',str(Path(__file__).with_name('encode_strong_dense_backbone.py')),
          '--inputs',str(a.root/'queries.private.json.gz'),'--model',str(a.root/'model'),
          '--data-root',str(a.data_root),'--work',str(secondary),'--batch','16','--gpu-fraction','.25',
          '--verify-prefix-cache',str(main_work/'bitcoin/documents.fp16.npy'),
          '--verify-corpus',str(a.data_root/'bitcoin/documents.jsonl')]
    for domain in domains:
        argv+=['--domain',domain]
    logfile=(a.root/f'{prefix}-encoder.log').open('ab',buffering=0)
    begun=time.perf_counter()
    child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=logfile,stderr=logfile,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu)))
    report.update(status='running_secondary',secondary_pid=child.pid,argv=argv,reused_query_vectors=True,new_query_model_inputs=0)
    write(report_path,report)

    def publish(include_partial=False):
        if (guard/'documents.fp16.npy').exists():
            report['publication_deferred']='Primary already completed the guard domain; retain separate cache for review'
            return
        check=secondary/'prefix-replication.json'
        if not check.exists():
            return
        verification=json.loads(check.read_text())
        if not verification['passed']:
            return
        report['prefix_replication']=verification
        for domain in domains:
            folder=secondary/domain
            target=main_work/domain
            if not folder.exists() or target.exists():
                continue
            complete=(folder/'documents.fp16.npy').exists() and (folder/'document-profile.json').exists()
            partial=include_partial and (folder/'document-progress.json').exists() and (folder/'documents.partial.npy').exists()
            if not complete and not partial:
                continue
            state=json.loads((folder/('document-profile.json' if complete else 'document-progress.json')).read_text())
            assert all(state['signature'][k]==v for k,v in expected.items())
            assert state['signature']['corpus_sha256']==packet['source_corpora'][domain]['corpus_sha256']
            assert state['signature']['batch']==16 and state['signature']['index_dtype']=='float16'
            # The guard domain is processed before every secondary-owned domain.
            assert ordered.index(domain)>ordered.index(guard_domain)
            if partial and not complete:
                write(folder/'parallel-resume-lineage.json',state)
            folder.rename(target)
            key='published_complete' if complete else 'published_partial'
            report[key][domain]=dict(completed=state['completed'],cost=state['cost'],vector_sha256=state.get('vector_sha256'))
            print('Parallel native cache published',domain,'complete' if complete else 'checkpoint',flush=True)
        write(report_path,report)

    while child.poll() is None:
        if guard.exists() or not Path(f'/proc/{a.primary_pid}').exists():
            report['status']='secondary_stopped_before_primary_late_domains'
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            publish(include_partial=True)
            break
        publish()
        time.sleep(2)
    else:
        report['status']='secondary_complete' if child.returncode==0 else 'secondary_failed_primary_unchanged'
        publish()
    report.update(secondary_returncode=child.returncode,secondary_driver_seconds=time.perf_counter()-begun,
                  unmeasured_overhead='Any post-checkpoint interrupted work is retained in logs but not asserted zero')
    write(report_path,report)
    logfile.close()
    print('Parallel scheduling finished',report['status'],flush=True)


if __name__=='__main__':
    main()
