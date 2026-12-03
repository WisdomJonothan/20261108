"""Audit the actual tokenized queries seen by the native fold rerankers, without judgments."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import json

from transformers import AutoTokenizer

from conditional_residual_retrieval import DOMAINS,load,save,file_sha
from score_query_fusion_ce import digest
from train_ce import split_raw_query,clean_query,compose_query

PUBLIC=Path(__file__).resolve().parents[1]/'results/analysis'


def grams(ids):
    return {tuple(ids[i:i+5]) for i in range(len(ids)-4)}


def main(root):
    model=root/'models/bge-reranker-v2-m3'
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    def ids(text):
        return tuple(tok(text,add_special_tokens=False)['input_ids'])
    def serving(text):
        title,body=split_raw_query(text)
        rendered=compose_query(clean_query(title),clean_query(body),'title',256)
        canonical=tok.decode(tok(rendered,add_special_tokens=False,truncation=True,max_length=256)['input_ids'])
        return ids(canonical)
    reserved={(r['domain'],r['qid']) for r in load(PUBLIC/'native_second_retriever_order_lock_20261203.json.gz')['queries']}
    work=root/'experiments/native-crossfit-20261203'
    queries={}
    for fold in range(3):
        raw=load(work/f'fold{fold}/held-inputs.private.json.gz')
        assert digest(raw['rows'])==raw['input_sha256']
        queries.update({(r['domain'],r['qid']):(fold,serving(r['query'])) for r in raw['rows']})
    assert len(queries)==1211
    fit_forms,rows,source_hashes={},[],{}
    for fold in range(3):
        fit={}
        for d in DOMAINS:
            src=work/f'fold{fold}/results/ce_train_groups_{d}.jsonl'
            source_hashes[f'{fold}/{d}']=file_sha(src)
            for line in src.read_text(encoding='utf8').splitlines():
                g=json.loads(line)
                key=(d,g['qid'])
                title=g['query_title'] or ''
                full=g['query_full']
                body=full[len(title):] if full.startswith(title) else full
                value=ids(compose_query(title,body,'title',64))
                assert key not in fit and queries[key][0]!=fold
                assert key not in fit_forms or fit_forms[key]==value
                fit[key]=fit_forms[key]=value
        assert len(fit) in (712,715)
        fit_by_text=defaultdict(list)
        inverted=defaultdict(set)
        fit_grams={}
        for k,v in fit.items():
            fit_by_text[v].append(k)
            fit_grams[k]=grams(v)
            for gram in fit_grams[k]:
                inverted[gram].add(k)
        for (d,q),(held,visible) in queries.items():
            if held!=fold:continue
            equals=sorted(fit_by_text.get(visible,[]))
            target=grams(visible)
            candidates=set().union(*(inverted[g] for g in target))
            matches=[]
            if len(visible)>=8:
                for k in sorted(candidates):
                    if len(fit[k])<8:continue
                    train=fit_grams[k]
                    overlap=len(train&target)/len(train|target)
                    if overlap>=.8:
                        matches.append([*k,overlap])
            family=sorted(k for k in fit if k[0]==d and k[1].rsplit('_',1)[0]==q.rsplit('_',1)[0])
            rows.append(dict(domain=d,qid=q,fold=fold,visible_token_sha256=digest(visible),visible_tokens=len(visible),
                             exact=equals,near=matches,prefix=family,in_replication=(d,q) in reserved))
    reconstruction=[]
    for key,tokens in sorted(fit_forms.items()):
        held=queries[key][1]
        common=next((i for i,(a,b) in enumerate(zip(tokens,held)) if a!=b),min(len(tokens),len(held)))
        reconstruction.append(dict(domain=key[0],qid=key[1],equal=tokens==held,train_tokens=len(tokens),
             serve_tokens=len(held),identical_prefix=common,train_sha256=digest(tokens),serve_sha256=digest(held)))
    summaries={}
    for name,select in [('all',rows),('replication',[r for r in rows if r['in_replication']])]:
        summaries[name]={k:sum(bool(r[k]) for r in select) for k in ('exact','near','prefix')}
        summaries[name].update(queries=len(select),any=sum(any(r[k] for k in ('exact','near','prefix')) for r in select),
                             empty_queries=sum(not r['visible_tokens'] for r in select))
    assert len(rows)==1211 and summaries['replication']['queries']==767
    out=PUBLIC/'native_visible_query_exposure_20261203.json.gz'
    save(out,dict(rows=rows,sha256=digest(rows),summaries=summaries,same_query=reconstruction,
        train_group_sha256=source_hashes,tokenizer_sha256=file_sha(model/'tokenizer.json')))
    print(summaries,'same-query differing',sum(not r['equal'] for r in reconstruction),'of',len(reconstruction))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    main(p.parse_args().root)
