"""Lock legal BRIGHT queries, native-text overlap flags and source model identities."""
import gzip
import hashlib
import html
import json
import re
from pathlib import Path

from prepare_bright_full_pipeline import DOMAINS,REVISION
from score_query_fusion_ce import digest,atomic_packet


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def normalized(text):
    return re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',text))).strip().casefold()


def main():
    root=Path('D:/RETECO')
    work=root/'experiments/bright-full-pipeline-20261202'
    native={}
    for split in ('train','dev'):
        for source in (root/'data/track1_tempo').glob(f'*/examples_{split}.jsonl'):
            for line in source.open(encoding='utf8'):
                if line.strip():
                    r=json.loads(line)
                    native.setdefault(normalized(r['query']),[]).append(dict(domain=source.parent.name,qid=r['id'],split=split))
    rows,public=[],[]
    for domain in DOMAINS:
        queries=json.loads((work/domain/'queries.private.json').read_text(encoding='utf8'))
        for q in queries:
            canonical=dict(dataset=domain,domain=domain,qid=str(q['id']),query=q['query'],size='BRIGHT')
            overlap=native.get(normalized(q['query']),[])
            rows.append(dict(canonical,excluded_ids=q['excluded_ids'],native_exact_overlap=overlap))
            public.append(dict(domain=domain,qid=str(q['id']),query_sha256=digest(q['query']),
                               excluded_ids_sha256=digest(q['excluded_ids']),native_exact_overlap=overlap))
    canonical=[{k:r[k] for k in ('dataset','domain','qid','query','size')} for r in rows]
    packet=dict(rows=rows,input_sha256=digest(rows),query_sha256=digest(canonical))
    destination=work/'queries.private.json.gz'
    if destination.exists():
        with gzip.open(destination,'rt',encoding='utf8') as stream:
            assert json.load(stream)==packet,'Preserve the earlier frozen queries'
    else:
        atomic_packet(destination,packet)
    adapter=root/'experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt'
    canonical_ce=root/'results/ce_ft/v2m3_pool8_e2/best/model.safetensors'
    zero_ce=root/'models/bge-reranker-v2-m3/model.safetensors'
    lock=dict(dataset='xlangai/BRIGHT',revision=REVISION,n=len(rows),rows=public,
              input_sha256=packet['input_sha256'],query_sha256=packet['query_sha256'],
              query_adapter_sha256=sha(adapter),canonical_ce_sha256=sha(canonical_ce),zero_ce_sha256=sha(zero_ce),
              overlap_queries=sum(bool(r['native_exact_overlap']) for r in rows),
              primary='All twelve original short-document collections; fixed four-cell core-pipeline transfer, no selection',
              status='Legal query fields only; no BRIGHT support labels read by preparation')
    output=Path(__file__).resolve().parents[1]/'results/analysis/bright_full_pipeline_query_lock_20261202.json'
    output.write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')
    print('BRIGHT legal queries locked',len(rows),'native exact overlaps',lock['overlap_queries'],flush=True)


if __name__=='__main__':
    main()
