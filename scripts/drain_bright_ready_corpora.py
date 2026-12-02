"""Run the already locked BRIGHT CE cells as local corpus caches finish.

Uses existing SSH host fingerprints and a process-only password environment
variable. Large transport duplicates live in a bounded remote RAM filesystem;
authoritative sources/results remain on the workstation. Never reads gold or
invokes the effectiveness grader. Every finished rank packet is independently
validated by predict_bright_full_pipeline.py before publication.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import paramiko


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--host', required=True)
    cli.add_argument('--username', required=True)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--remote', required=True)
    cli.add_argument('--python', required=True)
    cli.add_argument('--zero-model', required=True)
    cli.add_argument('--tuned-model', required=True)
    cli.add_argument('--domain', action='append', required=True)
    cli.add_argument('--gpu', type=int, default=0)
    a = cli.parse_args()
    scripts = Path(__file__).resolve().parent
    public = scripts.parent / 'results/analysis'
    pending = list(a.domain)
    while pending:
        ready = [d for d in pending if (a.work/d/'document-profile.json').exists()]
        if not ready:
            time.sleep(30)
            continue
        for domain in ready:
            output = public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
            if output.exists():
                pending.remove(domain)
                continue
            subprocess.run([sys.executable, str(scripts/'retrieve_bright_full_pipeline.py'),
                            '--work', str(a.work), '--domain', domain], check=True)
            client = paramiko.SSHClient()
            client.load_system_host_keys()
            client.connect(a.host, username=a.username, password=os.environ['RETECO_SSH_PASSWORD'], timeout=10)
            client.get_transport().set_keepalive(20)
            def command(code):
                _, stdout, stderr = client.exec_command(code)
                value = stdout.read().decode()
                error = stderr.read().decode(errors='replace')
                if stdout.channel.recv_exit_status():
                    raise RuntimeError(error)
                return value
            remote = a.remote.rstrip('/')
            assert remote.startswith('/dev/shm/') and '..' not in remote.split('/')
            source = a.work/domain/'data/track1_tempo'/domain/'documents.jsonl'
            available = int(command('df -B1 --output=avail /dev/shm | tail -1').strip())
            ram_available = int(float(command("awk '/MemAvailable:/ {print $2*1024}' /proc/meminfo").strip()))
            assert available > source.stat().st_size+16*1024**3
            assert ram_available > source.stat().st_size+32*1024**3
            command('mkdir -p '+shlex.quote(remote+'/scripts')+' '+shlex.quote(remote+'/'+domain+'/data/track1_tempo/'+domain))
            sftp = client.open_sftp()
            for name in ['score_query_fusion_ce.py','train_ce.py','run_chunk_rerank.py','lib_reteco.py','ir_metrics.py']:
                sftp.put(str(scripts/name), remote+'/scripts/'+name)
            folder = remote+'/'+domain
            for local, destination in [(source, folder+'/data/track1_tempo/'+domain+'/documents.jsonl'),
                                       (a.work/domain/'ce-inputs.private.json.gz', folder+'/ce-inputs.private.json.gz')]:
                expected = hashlib.file_digest(local.open('rb'), 'sha256').hexdigest()
                try:
                    exists = sftp.stat(destination)
                except OSError:
                    exists = None
                if exists is None:
                    sftp.put(str(local), destination+'.upload')
                    assert command('sha256sum '+shlex.quote(destination+'.upload')).split()[0] == expected
                    sftp.rename(destination+'.upload', destination)
                else:
                    assert command('sha256sum '+shlex.quote(destination)).split()[0] == expected
            for arm, model in [('zero', a.zero_model), ('tuned', a.tuned_model)]:
                destination = folder+'/ce-'+arm+'.private.json.gz'
                try:
                    sftp.stat(destination)
                    exists = True
                except OSError:
                    exists = False
                if not exists:
                    argv = [a.python, str(remote+'/scripts/score_query_fusion_ce.py'), '--inputs', folder+'/ce-inputs.private.json.gz',
                            '--data-root', folder+'/data/track1_tempo', '--model', model,
                            '--output', destination, '--checkpoint', folder+'/ce-'+arm+'-progress.private.json.gz',
                            '--gpu-fraction', '.1', '--retain-window-scores']
                    launch = "import subprocess,os,json,time; from pathlib import Path; p=Path("+repr(folder+'/scorer-phases.json')+"); phases=json.loads(p.read_text()) if p.exists() else []; start=time.perf_counter(); subprocess.run("+repr(argv)+",env=dict(os.environ,CUDA_VISIBLE_DEVICES="+repr(str(a.gpu))+"),check=True); phases.append(dict(arm="+repr(arm)+",scorer_process_seconds=time.perf_counter()-start)); p.write_text(json.dumps(phases,indent=2))"
                    # Launch detached, then poll this exact PID. Closing SSH does
                    # not terminate the scorer; a crash leaves its checkpoints.
                    code = "import subprocess; f=open("+repr(folder+'/scorer-'+arm+'.log')+",'ab',buffering=0); p=subprocess.Popen(["+repr(a.python)+",'-c',"+repr(launch)+"],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,close_fds=True); print(p.pid)"
                    state_path = a.work/domain/('queue-job-'+arm+'.json')
                    old_job = json.loads(state_path.read_text()) if state_path.exists() else None
                    old_pid = old_job['pid'] if old_job and old_job['remote_folder'] == folder else None
                    running = command('ps -p '+str(old_pid)+' -o args= || true') if old_pid else ''
                    if running and folder in running:
                        pid = old_pid
                    else:
                        pid = int(command(shlex.quote(a.python)+' -c '+shlex.quote(code)).strip())
                        state_path.write_text(json.dumps(dict(pid=pid,remote_folder=folder,arm=arm),indent=2))
                    print('Locked BRIGHT scorer launched', domain, arm, 'PID', pid, flush=True)
                    while True:
                        try:
                            sftp.stat(destination)
                            break
                        except OSError:
                            state = command('ps -p '+str(pid)+' -o stat= || true').strip()
                            if not state or state.startswith('Z'):
                                raise RuntimeError('Scorer failed: '+folder+'/scorer-'+arm+'.log')
                            time.sleep(20)
                sftp.get(destination, str(a.work/domain/('ce-'+arm+'.private.json.gz')))
            # Wait for the tiny phase-record write after the final atomic bank.
            time.sleep(1)
            sftp.get(folder+'/scorer-phases.json', str(a.work/domain/'scorer-phases.json'))
            sftp.close()
            client.close()
            subprocess.run([sys.executable, str(scripts/'predict_bright_full_pipeline.py'), '--work', str(a.work),
                            '--domain', domain, '--output', str(output)], check=True)
            for source_name, public_name in [('ce-zero.private.json.gz','zero_scores'),('ce-tuned.private.json.gz','tuned_scores'),
                                             ('scorer-phases.json','phases'),('retrieval.json.gz','retrieval')]:
                suffix = '.json' if source_name.endswith('.json') else '.json.gz'
                shutil.copyfile(a.work/domain/source_name, public/f'bright_full_pipeline_{domain}_{public_name}_20261202{suffix}')
            print('Validated complete BRIGHT rankings frozen', domain, flush=True)
            pending.remove(domain)


if __name__ == '__main__':
    main()
