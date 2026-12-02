"""Freeze three native TRAIN folds disjoint in positive documents and question text."""
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import random
import unicodedata

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import build_ce_train_groups
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from lib_reteco import load_qrels, read_trec_run
from score_query_fusion_ce import digest


def text_hash(text):
    value = unicodedata.normalize('NFKC',html.unescape(text)).lower()
    return hashlib.sha256(' '.join(value.split()).encode('utf8')).hexdigest()


def fixed_json(path, obj):
    if path.exists():
        assert json.loads(path.read_text(encoding='utf8'))==obj
    else:
        path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


def make_folds(root):
    rows, identities = [], {}
    for domain in DOMAINS:
        folder = root/'data/track1_tempo'/domain
        qrels = load_qrels(folder,'train')
        docs = {q:{d for d,y in rel.items() if y>0} for q,rel in qrels.items()}
        needed = set.union(*docs.values())
        texts = {}
        with (folder/'documents.jsonl').open(encoding='utf8') as f:
            for line in f:
                doc = json.loads(line)
                if doc['id'] in needed:
                    texts[doc['id']] = text_hash(doc['content'])
        assert texts.keys()==needed
        questions = {r['id']:r['query'] for r in map(json.loads,(folder/'examples_train.jsonl').read_text(encoding='utf8').splitlines())}
        assert questions.keys()==docs.keys()
        for qid in sorted(questions):
            links = {('query_text',text_hash(questions[qid]))}
            for doc in docs[qid]:
                links.add(('doc_id',domain,doc))
                links.add(('doc_text',texts[doc]))
            rows.append(dict(domain=domain,qid=qid,links=links))
        identities[domain] = {name:file_sha(folder/name) for name in ('qrels_train.txt','examples_train.jsonl','documents.jsonl')}
    keys, ii, jj = {}, [], []
    for i,r in enumerate(rows):
        for token in sorted(r['links']):
            j = keys.setdefault(token,len(keys))
            ii.append(i)
            jj.append(j)
    incidence = coo_matrix((np.ones(len(ii),dtype=np.int32),(ii,jj)),shape=(len(rows),len(keys))).tocsr()
    _, labels = connected_components(incidence @ incidence.T,directed=False)
    grouped = defaultdict(list)
    for i,label in enumerate(labels):
        grouped[int(label)].append(i)
    totals = Counter(r['domain'] for r in rows)
    loads = np.zeros((3,len(DOMAINS)),dtype=int)
    target = np.array([totals[d]/3 for d in DOMAINS])
    component_keys = {c:digest(['native-support-20261203',[(rows[i]['domain'],rows[i]['qid']) for i in ix]])
                      for c,ix in grouped.items()}
    for c,positions in sorted(grouped.items(),key=lambda pair:(-len(pair[1]),component_keys[pair[0]])):
        counts = Counter(rows[i]['domain'] for i in positions)
        added = np.array([counts[d] for d in DOMAINS])
        penalty = (((loads+added-target)**2-(loads-target)**2)/target**2).sum(axis=1)
        fold = min(range(3),key=lambda f:(penalty[f],digest([component_keys[c],f])))
        loads[fold] += added
        for i in positions:
            rows[i].update(fold=fold,component=component_keys[c])
    sets = [set().union(*(r['links'] for r in rows if r['fold']==f)) for f in range(3)]
    assert all(sets[i].isdisjoint(sets[j]) for i,j in [(0,1),(0,2),(1,2)])
    assert loads.min()>0 and loads.sum()==len(rows)==1211
    assignment = [{k:r[k] for k in ('domain','qid','fold','component')} for r in rows]
    return dict(rows=assignment,sha256=digest(assignment),sources=identities,domains=list(DOMAINS),
        folds_by_domain=loads.tolist(),component_count=len(grouped),largest_component=max(map(len,grouped.values())),
        disjoint_keys=['domain-scoped positive ID','normalized positive document text','normalized query text'])


def prepare_fold(root,work,public,plan,fold):
    folder = work/f'fold{fold}'
    (folder/'results').mkdir(parents=True,exist_ok=True)
    (folder/'runs').mkdir(exist_ok=True)
    rows = [r for r in plan['rows'] if r['fold']==fold]
    rng = random.Random(13)
    groups_profile, inputs, score_rows = {}, [], []
    build_ce_train_groups.ROOT = str(folder)
    for domain in DOMAINS:
        data = root/'data/track1_tempo'/domain
        dest = folder/'data/track1_tempo'/domain
        dest.mkdir(parents=True,exist_ok=True)
        held = {r['qid'] for r in rows if r['domain']==domain}
        examples = [json.loads(s) for s in (data/'examples_train.jsonl').read_text(encoding='utf8').splitlines()]
        queries = {r['id']:r['query'] for r in examples}
        fit = queries.keys()-held
        # These are private, deterministic model inputs. Keep the held fold's
        # labels and example text outside the fit program's data directory.
        with (dest/'examples_train.jsonl').open('w',encoding='utf8',newline='\n') as out:
            for q in sorted(fit):
                out.write(json.dumps(dict(id=q,query=queries[q]),ensure_ascii=False)+'\n')
        with (dest/'qrels_train.txt').open('w',encoding='utf8',newline='\n') as out:
            for line in (data/'qrels_train.txt').read_text(encoding='utf8').splitlines():
                if line.split()[0] in fit:
                    out.write(line+'\n')
        corpus = dest/'documents.jsonl'
        if not corpus.exists():
            os.link(data/'documents.jsonl',corpus)
        assert os.path.samefile(corpus,data/'documents.jsonl')
        run = root/'runs'/f'dense_mxbai_{domain}_train.trec'
        with run.open(encoding='utf8') as src, (folder/'runs'/run.name).open('w',encoding='utf8',newline='\n') as out:
            for line in src:
                if line.split()[0] in fit:
                    out.write(line)
        groups, stats = build_ce_train_groups.build_domain(domain,100,20,.7,rng,'mxbai')
        assert all(g['qid'] in fit for g in groups)
        with (folder/'results'/f'ce_train_groups_{domain}.jsonl').open('w',encoding='utf8',newline='\n') as out:
            for g in groups:
                out.write(json.dumps(g,ensure_ascii=False)+'\n')
        # This audit occurs after group construction, and does not modify groups.
        gold = load_qrels(data,'train')
        held_docs = {d for q in held for d,y in gold[q].items() if y>0}
        train_positive = {d['id'] for g in groups for d in g['docs'] if d['label']>0}
        train_negative = {d['id'] for g in groups for d in g['docs'] if d['label']==0}
        assert held_docs.isdisjoint(train_positive)
        groups_profile[domain] = dict(fitting_questions=len(fit),held_out_questions=len(held),
            group_rows_sha256=digest(groups),stats=stats,held_out_positive_ids_in_fit_negative_inventory=len(held_docs & train_negative),
            dense_run_sha256=file_sha(run))
        pool = read_trec_run(run)
        for q in sorted(held):
            ranked = pool[q][:100]
            docs = [r[2] for r in ranked]
            assert len(set(docs))==len(docs)==100
            inputs.append(dict(dataset=domain,domain=domain,qid=q,query=queries[q],docs=docs))
            score_rows.append(dict(domain=domain,qid=q,docs=docs,dense=[float(r[1]) for r in ranked]))
    # No held-out validation is loaded by the optimizer. A one-epoch run
    # supplies epoch1 directly, independently of any early-stopping score.
    empty = {d:[] for d in DOMAINS}
    fixed_json(folder/'empty-validation.json',dict(exclude=empty,eval=empty))
    qrows = [{k:r[k] for k in ('dataset','domain','qid','query')} for r in inputs]
    for name, packet in [('held-inputs.private.json.gz',dict(rows=inputs,input_sha256=digest(inputs),query_sha256=digest(qrows))),
                         ('held-retrieval.json.gz',dict(rows=score_rows,sha256=digest(score_rows)))]:
        dest = folder/name
        if dest.exists():
            assert load(dest)==packet
        else:
            save(dest,packet)
    fixed_json(public/f'native_crossfit_fold{fold}_preparation_20261203.json',
               dict(fold=fold,assignment_sha256=plan['sha256'],fit=groups_profile,
                    held_input_sha256=digest(inputs),held_retrieval_sha256=digest(score_rows)))
    print('Prepared fold',fold,'held',len(rows),'fit groups',sum(x['stats']['queries'] for x in groups_profile.values()),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('D:/RETECO'))
    cli.add_argument('--public',type=Path,default=Path(__file__).resolve().parents[1]/'results/analysis')
    args = cli.parse_args()
    work = args.root/'experiments/native-crossfit-20261203'
    plan = make_folds(args.root)
    fixed_json(args.public/'native_crossfit_assignment_20261203.json',plan)
    for fold in range(3):
        prepare_fold(args.root,work,args.public,plan,fold)
