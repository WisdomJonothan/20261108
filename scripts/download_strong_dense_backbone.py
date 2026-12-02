"""Download a pinned existing retriever with resumable, checksum-verified ranges."""
import hashlib
import json
from pathlib import Path
import shutil
import requests

REPO='AQ-MedAI/Diver-Retriever-1.7B'
REV='6b3242ce3928c447b66525b4f2240b6df375321b'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    folder=Path('D:/RETECO/models/diver-1.7b-6b3242ce')
    folder.mkdir(exist_ok=True)
    session=requests.Session()
    session.proxies={'https':'http://127.0.0.1:12334'}
    response=session.get(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true',timeout=30)
    response.raise_for_status()
    meta=response.json()
    assert meta['sha']==REV
    needed=[r for r in meta['siblings'] if r['rfilename'].endswith(('.json','.txt','.safetensors','.model'))]
    remaining=sum(r['size'] for r in needed if not (folder/r['rfilename']).exists())
    assert shutil.disk_usage(folder).free>remaining+8*1024**3,'Reserve eight GiB beyond the full download'
    outputs=[]
    for r in needed:
        name=r['rfilename']
        target=folder/name
        target.parent.mkdir(parents=True,exist_ok=True)
        expected=r.get('lfs',{}).get('sha256')
        if not target.exists():
            part=target.with_suffix(target.suffix+'.download')
            offset=part.stat().st_size if part.exists() else 0
            assert offset<=r['size']
            if expected and r['size']>8*1024*1024:
                with part.open('ab') as stream:
                    while offset<r['size']:
                        end=min(offset+4*1024*1024,r['size'])-1
                        for attempt in range(6):
                            host='hf-mirror.com' if attempt%2==0 else 'huggingface.co'
                            url=f'https://{host}/{REPO}/resolve/{REV}/{name}?download=true&part={offset}&attempt={attempt}'
                            try:
                                response=session.get(url,headers={'Range':f'bytes={offset}-{end}'},timeout=(15,30))
                                response.raise_for_status()
                                assert response.status_code==206
                                assert response.headers.get('Content-Range','').startswith(f'bytes {offset}-')
                                data=response.content
                                assert len(data)==end-offset+1
                                break
                            except (requests.RequestException,AssertionError):
                                print('Retry fixed model range',name,offset,attempt+1,flush=True)
                                if attempt==5:
                                    raise
                        stream.write(data)
                        stream.flush()
                        offset+=len(data)
                        if offset%(64*1024*1024)==0 or offset==r['size']:
                            print('Pinned retriever bytes',name,offset,'/',r['size'],flush=True)
            else:
                response=session.get(f'https://huggingface.co/{REPO}/resolve/{REV}/{name}',timeout=30)
                response.raise_for_status()
                part.write_bytes(response.content)
            assert part.stat().st_size==r['size']
            if expected:
                assert sha(part)==expected
            part.replace(target)
        assert target.stat().st_size==r['size']
        actual=sha(target)
        if expected:
            assert actual==expected
        elif r.get('blobId'):
            data=target.read_bytes()
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\x00'+data).hexdigest()==r['blobId']
        outputs.append(dict(name=name,bytes=r['size'],sha256=actual))
        print('Verified model artifact',name,flush=True)
    result=dict(repo=REPO,revision=REV,files=outputs,parameters='1.7B class, existing released model',
                purpose='New full-native-corpus backbone screening; no model training or generated data')
    (folder/'download-complete.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    public=Path(__file__).resolve().parents[1]/'results/analysis/strong_dense_backbone_model_identity_20261202.json'
    public.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
