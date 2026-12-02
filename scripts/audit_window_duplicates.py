"""Reconstruct exact canonical window identities without GPU inference or labels."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer
from run_chunk_rerank import windows_of
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    start=perf_counter()
    with gzip.open(args.work/'ce.private.json.gz','rt',encoding='utf8') as f:
        ce=json.load(f)
    assert digest(ce['rows'])==ce['row_sha256']
    by_domain=defaultdict(dict)
    for row in ce['rows']:
        for doc,info in zip(row['docs'],row['documents'],strict=True):
            counts=by_domain[row['domain']]
            if doc in counts:
                assert counts[doc]==info['model_inputs']
            counts[doc]=info['model_inputs']
    tok=AutoTokenizer.from_pretrained(args.root/'results/ce_ft/v2m3_pool8_e2/best',local_files_only=True)
    records=[]
    for domain,wanted in sorted(by_domain.items()):
        found=set()
        with (args.root/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                raw=json.loads(line)
                if raw['id'] not in wanted:
                    continue
                chunks=windows_of(tok,raw['content'],250,192)
                assert len(chunks)==wanted[raw['id']]
                hashes=[digest(c) for c in chunks]
                records.append(dict(domain=domain,docid=raw['id'],windows=len(chunks),
                                    unique_windows=len(set(hashes)),window_sha256=hashes))
                found.add(raw['id'])
        assert found==set(wanted)
        print('Window identities',domain,len(found),flush=True)
    packet=dict(rows=records,sha256=digest(records),ce_sha256=ce['row_sha256'],
                seconds=perf_counter()-start,model_calls=0,gpu_inference=False,
                unique_documents=len(records),windows=sum(r['windows'] for r in records),
                duplicate_windows=sum(r['windows']-r['unique_windows'] for r in records),
                documents_with_duplicates=sum(r['windows']>r['unique_windows'] for r in records))
    with gzip.open(args.output,'wt',encoding='utf8') as f:
        json.dump(packet,f,allow_nan=False)
    print({k:v for k,v in packet.items() if k!='rows'},flush=True)


if __name__=='__main__':
    main()
