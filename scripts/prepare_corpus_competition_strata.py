"""Freeze the rank-101–1000 training strata from archived mxbai rankings."""
import argparse
import json
from pathlib import Path

from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from score_query_fusion_ce import digest
from search_two_sided_dense import PUBLIC


LOCK=PUBLIC/'native_competition_strata_lock_20261203.json'


def prepare(root,work):
    groups=load(work/'groups.private.json.gz')
    assert digest(groups['rows'])==groups['sha256']
    strata={};inputs={}
    for domain in DOMAINS:
        wanted={r['qid']:r for r in groups['rows'] if r['domain']==domain}
        path=root/'runs'/f'dense_mxbai_{domain}_train.trec'
        inputs[domain]=file_sha(path)
        rankings={q:{} for q in wanted}
        with path.open(encoding='utf8') as stream:
            for line in stream:
                q,_,doc,rank,_,_=line.split()
                if q in wanted:
                    n=int(rank)
                    if n<=1000:
                        assert n not in rankings[q]
                        rankings[q][n]=doc
        for q,rank in rankings.items():
            assert set(rank)==set(range(1,1001)) and len(set(rank.values()))==1000
            assert set(rank[i] for i in range(1,101))==set(wanted[q]['group'][:100])
            strata[domain,q]=[rank[i] for i in range(101,1001)]
    rows=[strata[r['domain'],r['qid']] for r in groups['rows']]
    assert len(rows)==1211
    lock=dict(rows_sha256=digest(rows),group_sha256=groups['sha256'],archive_hashes=inputs,
              near_first_rank=101,near_last_rank=1000,questions=len(rows))
    save(work/'strata.private.json.gz',dict(rows=rows,**lock))
    LOCK.write_text(json.dumps(lock,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--work',type=Path,required=True)
    a=cli.parse_args();prepare(a.root,a.work)
