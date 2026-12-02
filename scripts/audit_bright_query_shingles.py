"""Label-free lexical source-overlap audit; no relevance or answer fields."""
from collections import Counter, defaultdict
import hashlib
import html
import json
from pathlib import Path
import re
from time import perf_counter
from conditional_residual_retrieval import load
from score_query_fusion_ce import digest


def words(text):
    text=html.unescape(re.sub(r'<[^>]*>',' ',text))
    return re.findall(r'[a-z0-9]+',text.lower())


def shingles(tokens):
    return {tuple(tokens[i:i+5]) for i in range(len(tokens)-4)}


def main():
    begun=perf_counter()
    root=Path('D:/RETECO')
    packet=load(root/'experiments/bright-full-pipeline-20261202/queries.private.json.gz')
    assert digest(packet['rows'])==packet['input_sha256']
    native=[]
    sources={}
    inverted=defaultdict(list)
    for path in sorted((root/'data/track1_tempo').glob('*/examples_*.jsonl')):
        if path.stem not in ('examples_train','examples_dev'):
            continue
        sources[str(path.relative_to(root/'data/track1_tempo'))]=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        for line in path.open(encoding='utf8'):
            if not line.strip():continue
            row=json.loads(line)
            tokens=words(row['query'])
            grams=shingles(tokens)
            record=dict(domain=path.parent.name,qid=row['id'],split=path.stem.split('_')[-1],
                        token_count=len(tokens),shingles=grams)
            i=len(native)
            native.append(record)
            if len(tokens)>=50:
                for gram in grams:inverted[gram].append(i)
    matches=[]
    for row in packet['rows']:
        tokens=words(row['query'])
        if len(tokens)<50:continue
        grams=shingles(tokens)
        shared=Counter(i for gram in grams for i in inverted.get(gram,()))
        for i,count in shared.items():
            other=native[i]
            containment=count/min(len(grams),len(other['shingles']))
            if count>=25 and containment>=.8:
                matches.append(dict(bright_domain=row['domain'],bright_qid=row['qid'],
                    native_domain=other['domain'],native_qid=other['qid'],native_split=other['split'],
                    shared_five_word_shingles=count,smaller_set_containment=containment,
                    bright_tokens=len(tokens),native_tokens=other['token_count']))
    matches.sort(key=lambda r:(r['bright_domain'],r['bright_qid'],r['native_domain'],r['native_qid']))
    affected={(r['bright_domain'],r['bright_qid']) for r in matches}
    exact={(r['domain'],r['qid']) for r in packet['rows'] if r['native_exact_overlap']}
    result=dict(query_sha256=packet['query_sha256'],native_source_sha256=sources,
        criterion='At least50 alphanumeric tokens in both queries, at least25 shared distinct five-word shingles, containment in smaller shingle set >=0.8; HTML unescaped/stripped, lowercase',
        matches=matches,matched_pairs=len(matches),matched_bright_queries=len(affected),
        exact_or_shingle_overlap_queries=len(affected|exact),remaining_queries=len(packet['rows'])-len(affected|exact),
        elapsed_seconds=perf_counter()-begun,no_gold_read=True,
        interpretation='Lexical source-text overlap sensitivity, not semantic adjudication or proof of exhaustive training-data separation')
    (root/'github_repo/results/analysis/bright_query_shingle_overlap_20261202.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('BRIGHT lexical overlap audit',len(matches),'pairs',len(affected),'questions; exact-or-shingle removed',len(affected|exact),'remaining',result['remaining_queries'])


if __name__=='__main__':main()
