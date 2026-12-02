"""Compare projected external inputs with native training texts without external labels."""
from collections import Counter,defaultdict
import argparse
import json
from pathlib import Path

from audit_bright_query_shingles import shingles,words
from audit_train_temporal_guidance import norm
from conditional_residual_retrieval import DOMAINS,file_sha,load,save
from score_query_fusion_ce import digest


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--study',choices=('godot','crux','longmemeval'),default='godot')
    study=cli.parse_args().study
    root=Path('D:/RETECO')
    repo=Path(__file__).resolve().parents[1]
    res=repo/'results'
    stem={'godot':'freshstack_godot','crux':'coveragebench_crux','longmemeval':'longmemeval_date'}[study]
    folder_name='longmemeval-temporal' if study=='longmemeval' else stem.replace('_','-')
    work=root/('experiments/'+folder_name+'-20261203')
    public=res/'analysis'
    lock=json.loads((public/f'{stem}_lock_20261203.json').read_text())
    targets=defaultdict(list)
    if study=='longmemeval':
        projected=work/'inference.private.json.gz'
        assert file_sha(projected)==lock['inputs_sha256']
        pack=load(projected)
        for doc,body in pack['documents'].items():
            s=norm(body)
            if s:
                targets[digest(s)].append(doc)
        external=[dict(qid=r['qid'],query=r['question']) for r in pack['rows']]
        corpus_hash=digest(pack['documents'])
        query_hash=digest(external)
        document_count=len(pack['documents'])
    else:
        source=work/f'data/{study}/documents.jsonl'
        corpus_hash=file_sha(source)
        assert corpus_hash==lock['corpus_sha256']
        for line in source.open(encoding='utf8'):
            d=json.loads(line)
            s=norm(d['content'])
            if s:
                targets[digest(s)].append(d['id'])
        if study=='godot':
            external=json.loads((work/'queries.private.json').read_text(encoding='utf8'))
        else:
            packet=load(work/'ce-inputs.private.json.gz')
            assert digest(packet['rows'])==packet['input_sha256']==lock['input_sha256']
            external=[dict(qid=r['qid'],query=r['query']) for r in packet['rows']]
        query_hash=digest(external)
        assert query_hash==lock['query_rows_sha256']
        document_count=lock.get('documents',lock.get('candidate_documents'))
    external_q=[(r['qid'],norm(r['query']),words(r['query'])) for r in external]
    external_q=[(qid,text,tokens,shingles(tokens)) for qid,text,tokens in external_q]
    exposure=json.loads((public/'native_ce_exposure_20261203.json').read_text())
    split=json.loads((res/'val_qids_e2.json').read_text())
    assert digest(split)==exposure['split_sha256'] or file_sha(res/'val_qids_e2.json')==exposure['split_sha256']
    doc_matches,query_matches=[],[]
    stats=Counter()
    for domain in DOMAINS:
        folder=root/'data/track1_tempo'/domain
        fit=[json.loads(l) for l in (res/f'ce_train_groups_{domain}.jsonl').read_text(encoding='utf8').splitlines()]
        assert digest(fit)==exposure['source_identities'][domain]['group_rows_sha256']
        fitted={g['qid'] for g in fit}-set(split['exclude'][domain])
        inventory=defaultdict(set)
        for g in fit:
            if g['qid'] in fitted:
                for d in g['docs']:
                    inventory[d['id']].add('fit_group_positive' if d['label']>0 else 'fit_group_unlabeled')
        for line in (folder/'examples_train.jsonl').open(encoding='utf8'):
            r=json.loads(line)
            for d in r['gold_ids']:
                inventory[d].add('official_train_positive')
            text=norm(r['query']);tokens=words(r['query']);grams=shingles(tokens)
            stats['train_questions']+=1
            for q,ext_text,ext_tokens,ext_grams in external_q:
                exact=text==ext_text
                shared=len(grams&ext_grams) if min(len(tokens),len(ext_tokens))>=50 else 0
                containment=shared/min(len(grams),len(ext_grams)) if shared else 0.
                if exact or shared>=25 and containment>=.8:
                    query_matches.append(dict(native_domain=domain,native_qid=r['id'],external_qid=q,
                                              normalized_exact=exact,shared_shingles=shared,containment=containment))
        found=set()
        for line in (folder/'documents.jsonl').open(encoding='utf8'):
            d=json.loads(line);doc=d['id']
            if doc not in inventory:
                continue
            found.add(doc)
            text=norm(d['content'])
            matched=targets.get(digest(text),()) if text else ()
            if matched:
                doc_matches.append(dict(native_domain=domain,native_doc=doc,roles=sorted(inventory[doc]),
                                        external_ids=matched,normalized_characters=len(text)))
        assert found==inventory.keys()
        stats['compared_native_doc_ids']+=len(found)
        stats['fitted_queries']+=len(fitted)
    assert stats['train_questions']==1211 and stats['fitted_queries']==942 and len(external)=={'godot':99,'crux':150,'longmemeval':133}[study]
    save(public/f'{stem}_native_overlap_20261203.json.gz',
         dict(scope='Native TRAIN and projected external inputs only, no external judgments; no dev input',
              native=dict(stats),external_queries=len(external),external_documents=document_count,
              normalized_document_matches=doc_matches,query_exact_or_shingle_matches=query_matches,
              external_corpus_sha256=corpus_hash,query_sha256=query_hash))
    print('Native input counts',dict(stats),'external query matches',len(query_matches),'native matching documents',len(doc_matches))


if __name__=='__main__':
    main()
