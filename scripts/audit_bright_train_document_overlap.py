"""Label-blind BRIGHT overlap audit against known-positive native TRAIN documents."""
import collections
import hashlib
import json
from pathlib import Path
from time import perf_counter

from audit_train_temporal_guidance import norm
from conditional_residual_retrieval import save
from lib_reteco import load_qrels
from prepare_bright_full_pipeline import DOMAINS


def fingerprint(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def main():
    root=Path('D:/RETECO')
    work=root/'experiments/bright-full-pipeline-20261202'
    started=perf_counter()
    native=collections.defaultdict(list)
    for domain in sorted((root/'data/track1_tempo').iterdir()):
        if not (domain/'qrels_train.txt').exists():
            continue
        labels=load_qrels(domain,'train')
        wanted={d for documents in labels.values() for d,r in documents.items() if r>0}
        with (domain/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                d=json.loads(line)
                if d['id'] in wanted:
                    native[fingerprint(d['content'])].append(dict(domain=domain.name,docid=d['id']))
        print('Native positive source text hashed',domain.name,len(wanted),flush=True)
    output={}
    for domain in DOMAINS:
        matches=[]
        count=0
        with (work/domain/'data/track1_tempo'/domain/'documents.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                d=json.loads(line)
                count+=1
                f=fingerprint(d['content'])
                if f in native:
                    matches.append(dict(docid=d['id'],normalized_sha256=f,native_positive_documents=native[f],
                                        normalized_characters=len(norm(d['content']))))
        output[domain]=dict(documents=count,matches=matches,matching_documents=len(matches))
        print('BRIGHT source overlap',domain,len(matches),'/',count,flush=True)
    save(root/'github_repo/results/analysis/bright_native_positive_document_overlap_20261202.json.gz',
         dict(domains=output,native_unique_positive_texts=len(native),seconds=perf_counter()-started,
              scope='Native TRAIN positive-document text overlap only; HTML/space/case normalization. No BRIGHT relevance labels read. This is source reuse, not automatic proof of benchmark-label exposure or exhaustive paraphrase detection.'))


if __name__=='__main__':
    main()
