"""Build a label-separated snippet retrieval transfer from the TiQ author release."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time
from unicodedata import normalize

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from lib_reteco import read_trec_run


AUTHOR = {
    "train":"e7314d344530db826a906cb9250ffc695ce1ed25e60c5c2edddcb5b7af1393c4",
    "dev":"263993a645a9710e3a8217b0704535ed361fd8962e351fb88c353023e4eec037",
    "test":"4fe71dd62ba3eeeb35c5c449119d18e36c8f4c87be73e39fb1fabb3fc0ef15f2",
}
COUNTS = {"train":6000,"dev":2000,"test":2000}
ROLES = ("main","constraint")


def doc_key(text):
    cleaned = " ".join(normalize("NFKC",text).casefold().split())
    return sha256(cleaned.encode()).hexdigest()


def write_jsonl(path, rows):
    with path.open("x",encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row,ensure_ascii=False)+"\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def prepare(args):
    start=perf_counter()
    documents, support, topics = {}, {}, {}
    for split,sha in AUTHOR.items():
        path=args.source/f"{split}.json"
        if file_sha(path)!=sha:
            raise ValueError("The author data bytes differ from the pinned release")
        rows=json.loads(path.read_text(encoding="utf-8"))
        if len(rows)!=COUNTS[split] or len({row["id"] for row in rows})!=len(rows):
            raise ValueError("The released split is missing unique question IDs")
        roles, queries = {}, []
        for q in rows:
            qid=str(q["id"])
            snippets={}
            for role in ROLES:
                identifiers=[]
                for text,kind,period in q["evidence"][role]:
                    if not text.strip() or not kind or len(period)!=2:
                        raise ValueError("Invalid author evidence record")
                    doc=doc_key(text)
                    documents.setdefault(doc,text)
                    identifiers.append(doc)
                if not identifiers:
                    raise ValueError("Missing an author evidence role")
                snippets[role]=list(dict.fromkeys(identifiers))
            roles[qid]=snippets | {"relation":q["temporal_relation"]}
            queries.append(dict(id=qid,query=q["question"]))
        support[split], topics[split] = roles,queries
    args.work.mkdir(parents=True,exist_ok=True)
    docs_path=args.work/"documents.jsonl"
    write_jsonl(docs_path,(dict(id=k,content=documents[k]) for k in sorted(documents)))
    hashes={}
    for split in COUNTS:
        topic_path=args.work/f"examples_{split}.jsonl"
        gold_path=args.work/f"roles_{split}.private.json.gz"
        if gold_path.exists():
            raise ValueError("Use fresh local corpus outputs")
        write_jsonl(topic_path,topics[split])
        save(gold_path,support[split])
        hashes[split]=dict(topics=file_sha(topic_path),roles=file_sha(gold_path),questions=len(topics[split]),
                           relations=dict(Counter(r["relation"] for r in support[split].values())))
    save(args.output,dict(author_sha256=AUTHOR, corpus_sha256=file_sha(docs_path), documents=len(documents),
                          splits=hashes,pooling_seconds=perf_counter()-start))


def retrieve(args):
    start,cpu=perf_counter(),process_time()
    packet=load(args.lock)
    paths=(args.work/"documents.jsonl",args.work/f"examples_{args.split}.jsonl")
    if [file_sha(p) for p in paths]!=[packet["corpus_sha256"],packet["splits"][args.split]["topics"]]:
        raise ValueError("The prepared corpus or questions changed")
    docs,queries=map(read_jsonl,paths)
    text=[d["content"] for d in docs]
    query_text=[q["query"] for q in queries]
    ids=np.asarray([d["id"] for d in docs])
    settings={"word":dict(analyzer="word",ngram_range=(1,2),min_df=2),
              "char":dict(analyzer="char_wb",ngram_range=(3,5),min_df=2)}
    bank={}
    for name,config in settings.items():
        vectorizer=TfidfVectorizer(**config,sublinear_tf=True,dtype=np.float32)
        matrix=vectorizer.fit_transform(text)
        query=vectorizer.transform(query_text)
        rankings=[]
        for i in range(0,len(queries),64):
            block=(query[i:i+64] @ matrix.T).toarray()
            for scores in block:
                candidates=np.argsort(-scores,kind="stable")[:100]
                rankings.append(ids[candidates].tolist())
        bank[name]=rankings
    rows=[]
    for q,word,char in zip(queries,bank["word"],bank["char"],strict=True):
        mixed=list(dict.fromkeys(value for pair in zip(word,char,strict=True) for value in pair))[:100]
        rows.append(dict(qid=q["id"],word=word,char=char,mixed=mixed))
    save(args.output,dict(split=args.split,rows=rows,lock_sha256=file_sha(args.lock),
                          settings={k:v | {"sublinear_tf":True} for k,v in settings.items()},
                          counts=dict(model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0),
                          wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu))


def pack(args):
    lock=load(args.lock)
    corpus=args.work/"documents.jsonl"
    questions=args.work/f"examples_{args.split}.jsonl"
    if file_sha(corpus)!=lock["corpus_sha256"] or file_sha(questions)!=lock["splits"][args.split]["topics"]:
        raise ValueError("Dense predictions must target the frozen corpus and questions")
    ids={row["id"] for row in read_jsonl(corpus)}
    topics=[q["id"] for q in read_jsonl(questions)]
    names, ranks, meta={}, {}, {}
    for name,run_file,meta_file in args.run:
        if name in names or name in ("qid", "metric"):
            raise ValueError("Each run must have a distinct policy name")
        path, metadata=Path(run_file),Path(meta_file)
        run=read_trec_run(path)
        if set(run)!=set(topics):
            raise ValueError(f"A ranking is missing topics for {name}")
        ranks[name]={}
        for q,values in run.items():
            pos,_,doc=zip(*values,strict=True)
            if tuple(range(1,101))!=pos or len(set(doc))!=100 or not ids.issuperset(doc):
                raise ValueError("The run must contain 100 unique ranked snippets from the frozen pool")
            ranks[name][q]=doc
        names[name]={"rankings":file_sha(path),"metadata":file_sha(metadata)}
        meta[name]=json.loads(metadata.read_text(encoding="utf-8"))
    if "dense" in ranks:
        for a in ("ce","dense_ce"):
            if a in ranks and any(set(ranks[a][q])!=set(ranks["dense"][q]) for q in topics):
                raise ValueError("The CE and fusion must rerank exactly the fixed dense pool")
    rows=[{"qid":q} | {a:ranks[a][q] for a in names} for q in topics]
    save(args.output,dict(split=args.split,rows=rows,lock_sha256=file_sha(args.lock),
                          arms=list(names),sources=names,metadata=meta))



def score(args):
    start=perf_counter()
    packet=load(args.predictions)
    lock=load(args.lock)
    if packet["lock_sha256"]!=file_sha(args.lock):
        raise ValueError("The predictions target another corpus")
    gold_path=args.work/f"roles_{packet['split']}.private.json.gz"
    if file_sha(gold_path)!=lock["splits"][packet["split"]]["roles"]:
        raise ValueError("The held evidence associations changed")
    labels=load(gold_path)
    if set(labels)!={r["qid"] for r in packet["rows"]} or len(labels)!=len(packet["rows"]):
        raise ValueError("Unexpected retrieval evaluation roster")
    by_relation={}
    rows=[]
    arms=packet.get("arms",("word","char","mixed"))
    for row in packet["rows"]:
        r=labels[row["qid"]]
        roles=[set(r[key]) for key in ROLES]
        relevant=set.union(*roles)
        outcome={}
        for name in arms:
            run=row[name]
            if len(set(run))!=100:
                raise ValueError("The fixed run must contain 100 distinct evidence snippets")
            outcome[name]=dict(ndcg10=ndcg_at_k(run[:10],relevant),
                               recall100=len(relevant.intersection(run))/len(relevant),
                               both10=int(all(s.intersection(run[:10]) for s in roles)),
                               both100=int(all(s.intersection(run) for s in roles)))
        rows.append(dict(qid=row["qid"],relation=r["relation"],metrics=outcome,
                         disjoint_roles=not roles[0].intersection(roles[1])))
        by_relation.setdefault(r["relation"],[]).append(outcome)
    def summary(group):
        return {arm:{m:mean(q[arm][m] for q in group) for m in group[0][arm]}
                for arm in group[0]}
    result=summary([r["metrics"] for r in rows])
    paired=None
    if "dense" in arms and len(arms)>1:
        comparisons=[(arm,m) for arm in arms if arm!="dense" for m in ("ndcg10","both10")]
        values=np.asarray([[r["metrics"][a][m]-r["metrics"]["dense"][m] for a,m in comparisons] for r in rows])
        support=[dict(corpus_sha256=lock["corpus_sha256"],
                      positive_ids=labels[r["qid"]]["main"]+labels[r["qid"]]["constraint"]) for r in rows]
        paired=paired_intervals(support,[np.arange(len(rows))],values,["all"],
                                [f"{a}_vs_dense/{m}" for a,m in comparisons])
    save(args.output,dict(split=packet["split"],predictions_sha256=file_sha(args.predictions),
                          scores=result,by_relation={k:summary(v) for k,v in by_relation.items()},
                          disjoint_roles=dict(n=sum(r["disjoint_roles"] for r in rows),
                                              scores=summary([r["metrics"] for r in rows if r["disjoint_roles"]])),
                          paired=paired,queries=len(rows),rows=rows,evaluation_seconds=perf_counter()-start))
    print(result,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for name,paths in (("prepare",("source",)),("retrieve",("lock",)),("pack",("lock",)),("score",("lock","predictions"))):
        a=sub.add_parser(name)
        for k in ("work","output",*paths):
            a.add_argument("--"+k,type=Path,required=True)
        if name in ("retrieve","pack"):
            a.add_argument("--split",choices=COUNTS,required=True)
        if name=="pack":
            a.add_argument("--run",action="append",nargs=3,required=True,metavar=("ARM","TREC","METADATA"))
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    {"prepare":prepare,"retrieve":retrieve,"pack":pack,"score":score}[args.stage](args)


if __name__=="__main__":
    main()
