"""Persist completed RAM-cache domains and freeze native ranks without labels."""
import argparse
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import time
import paramiko
from conditional_residual_retrieval import load, file_sha
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--host', required=True)
    cli.add_argument('--username', required=True)
    cli.add_argument('--remote', required=True)
    cli.add_argument('--persistent-mirror', help='Verified persistent server archive to use for new vectors when workstation space is low')
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/strong-dense-backbone-20261202'))
    a = cli.parse_args()
    scripts = Path(__file__).resolve().parent
    public = scripts.parent/'results/analysis'
    packet = load(a.work/'queries.private.json.gz')
    assert digest(packet['rows']) == packet['sha256']
    pending = set(packet['source_corpora'])
    verified = set()
    root = a.remote.rstrip('/')+'/work'
    while pending:
        client = paramiko.SSHClient()
        client.load_system_host_keys()
        client.connect(a.host,username=a.username,password=os.environ['RETECO_SSH_PASSWORD'],timeout=10)
        client.get_transport().set_keepalive(20)
        sftp = client.open_sftp()
        def exists(path):
            try:
                sftp.stat(path)
                return True
            except FileNotFoundError:
                return False
        for domain in sorted(pending):
            remote = root+'/'+domain
            cache = a.work/'server'/domain
            local = a.work/domain
            cache.mkdir(exist_ok=True)
            local.mkdir(exist_ok=True)
            profile_path = cache/'document-profile.json'
            vector = cache/'documents.fp16.npy'
            if not exists(remote+'/documents.fp16.npy') or not exists(remote+'/document-profile.json'):
                continue
            if domain not in verified:
                sftp.get(remote+'/document-profile.json',str(profile_path))
                profile = json.loads(profile_path.read_text())
                if not vector.exists():
                    size = sftp.stat(remote+'/documents.fp16.npy').st_size
                    if shutil.disk_usage(a.work).free > size+5*1024**3:
                        partial = vector.with_suffix('.download')
                        sftp.get(remote+'/documents.fp16.npy',str(partial))
                        assert file_sha(partial) == profile['vector_sha256']
                        partial.replace(vector)
                    elif a.persistent_mirror:
                        archive = a.persistent_mirror.rstrip('/')+'/'+domain
                        if not exists(archive+'/document-profile.json'):
                            continue
                        archived = archive+'/documents.fp16.npy'
                        with sftp.open(archive+'/document-profile.json') as fh:
                            archive_profile=json.loads(fh.read())
                        assert archive_profile==profile and sftp.stat(archived).st_size==size
                        _,stdout,_=client.exec_command('sha256sum -- '+shlex.quote(archived))
                        archived_sha=stdout.read().decode().split()[0]
                        assert stdout.channel.recv_exit_status()==0 and archived_sha==profile['vector_sha256']
                        (cache/'persistent-vector-location.json').write_text(json.dumps(dict(
                            host=a.host,path=archived,bytes=size,sha256=archived_sha),indent=2)+'\n')
                        print('Native vector persisted on server data volume',domain,flush=True)
                    else:
                        raise RuntimeError('Insufficient workstation archive capacity for '+domain)
                if vector.exists():
                    assert file_sha(vector) == profile['vector_sha256']
                assert profile['signature']['corpus_sha256'] == packet['source_corpora'][domain]['corpus_sha256']
                shutil.copyfile(profile_path,public/f'strong_dense_backbone_{domain}_index_profile_20261202.json')
                verified.add(domain)
                print('Persistent native index backup verified',domain,flush=True)
            rank_path = public/f'strong_dense_backbone_{domain}_rankings_20261202.json.gz'
            if rank_path.exists():
                pending.remove(domain)
                continue
            if not exists(remote+'/ce.private.json.gz') or not exists(remote+'/scorer-phase.json'):
                continue
            for name in ['retrieval.json.gz','ce-inputs.private.json.gz','ce.private.json.gz','scorer-phase.json']:
                target = local/name
                # Preserve the already frozen workstation first-domain retrieval.
                # A server copy remains available as provenance; CE identities
                # must still match the authoritative local prediction input.
                if target.exists() and name in ('retrieval.json.gz','ce-inputs.private.json.gz'):
                    target = local/(name.replace('.json','.server.json'))
                partial = target.with_suffix(target.suffix+'.download')
                sftp.get(remote+'/'+name,str(partial))
                partial.replace(target)
            retrieval = load(local/'retrieval.json.gz')
            bank = load(local/'ce.private.json.gz')
            assert digest(retrieval['rows']) == retrieval['sha256']
            assert digest(bank['rows']) == bank['row_sha256']
            assert all((r['qid'],r['domain'],r['docs']) == (b['qid'],b['domain'],b['docs'])
                       for r,b in zip(retrieval['rows'],bank['rows'],strict=True))
            project_root = a.work.parents[1]
            subprocess.run([sys.executable,str(scripts/'score_backbone_old_space.py'),'--root',str(project_root),'--domain',domain],check=True)
            subprocess.run([sys.executable,str(scripts/'predict_strong_dense_backbone.py'),'--work',str(a.work),
                            '--baseline',str(project_root/'experiments/adapted-probe-bge-20261202/retrieval.json.gz'),
                            '--domain',domain,'--output',str(rank_path)],check=True)
            shutil.copyfile(local/'retrieval.json.gz',public/f'strong_dense_backbone_{domain}_retrieval_20261202.json.gz')
            shutil.copyfile(local/'scorer-phase.json',public/f'strong_dense_backbone_{domain}_scorer_phase_20261202.json')
            shutil.copyfile(local/'ce.private.json.gz',public/f'strong_dense_backbone_{domain}_scores_20261202.json.gz')
            shutil.copyfile(local/'old-space-scores.json.gz',public/f'strong_dense_backbone_{domain}_old_space_scores_20261202.json.gz')
            pending.remove(domain)
            print('Native complete rankings frozen without grading',domain,'remaining',len(pending),flush=True)
        sftp.close()
        client.close()
        if pending:
            time.sleep(30)


if __name__ == '__main__':
    main()
