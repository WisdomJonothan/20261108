"""Test one depth-101–300 substitution at a fixed 30-document reading budget."""
import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from benchmark_pairwise_replacement_v2 import STOP, WORDS, strip_html
from conditional_residual_retrieval import DOMAINS, file_sha, load, save
from cross_source_rank_roles import key
from eval_train_deep_candidate_compression import features, ideal, read_ranks
from lib_reteco import load_examples
from official.scorer import load_qrels
from score_query_fusion_ce import digest


POLICIES = ("pointwise", "swap", "context_swap", "pointwise_same_queries")
HEAD = 29
BODY_CHARS = 4096


def literals(text):
    words = WORDS.findall(strip_html(text).lower())
    terms = {w for w in words if len(w) >= 3 and w not in STOP}
    years = {w for w in terms if len(w)==4 and w.isdigit() and 1000<=int(w)<=2099}
    return words, terms, years


def document_view(path, wanted):
    views, count = {}, 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            d = row["id"]
            if d in wanted:
                sample = row["content"][:BODY_CHARS]
                words, terms, _ = literals(sample)
                views[d] = (terms, set(zip(words, words[1:])))
                count += len(sample)
                if views.keys()==wanted:
                    return views, count
    raise ValueError(f"Original corpus missing {len(wanted-views.keys())} candidate documents")


def content_matrix(query, doc_views):
    words, terms, years = literals(query)
    vocabulary = sorted(terms)
    pairs = {(a,b) for a,b in zip(words,words[1:]) if a in terms and b in terms}
    present = np.array([[t in v for t in vocabulary] for v,_ in doc_views],dtype=np.float32)
    df = present.sum(0)
    idf = np.log1p((len(present)-df+.5)/(df+.5))
    residual = idf/(1+present[:HEAD].sum(0))
    score = present @ idf / max(idf.sum(),1e-6)
    unseen = present @ residual / max(residual.sum(),1e-6)
    bigrams = [len(pairs & b)/max(1,len(pairs)) for _,b in doc_views]
    explicit_year = [len(years & v)/max(1,len(years)) for v,_ in doc_views]
    return np.column_stack((score,bigrams,explicit_year)), unseen


def build(args):
    start,cpu=perf_counter(),process_time()
    a=args.archive
    assignment=json.loads((a/"native_crossfit_assignment_20261203.json").read_text(encoding="utf-8"))
    guidance=a/"official_query_guidance_factorial_predictions_20261212.json.gz"
    sources={key(r):r["source_ranks"] for r in load(guidance)["rows"]}
    if assignment["sha256"]!=digest(assignment["rows"]) or set(sources)!={key(r) for r in assignment["rows"]}:
        raise ValueError("Retrieval views and validated training folds must use the same questions")
    groups=defaultdict(list)
    for r in assignment["rows"]:
        groups[r["domain"]].append(r)
    packets, fingerprints, costs = [], {}, {}
    for domain, rows in groups.items():
        begin=perf_counter()
        run=args.runs/f"dense_mxbai_{domain}_train.trec"
        folder=args.data/domain
        topics=folder/"examples_train.jsonl"
        corpus=folder/"documents.jsonl"
        by_query=read_ranks(run,{r["qid"] for r in rows})
        queries, text=load_examples(folder,"train")
        qtext=dict(zip(map(str,queries),text,strict=True))
        needed={d for query in by_query.values() for i,_,d in query[:300] if i<=30 or i>100}
        dv, chars=document_view(corpus,needed)
        for row in rows:
            ranked=by_query[row["qid"]]
            if len(ranked)<300:
                raise ValueError("Missing deep mxbai candidates")
            doc_ids=[d for i,_,d in ranked[:300] if i<=30 or i>100]
            x=features(ranked,sources[key(row)])[np.r_[0:30,100:300]]
            c, residual=content_matrix(qtext[row["qid"]],[dv[d] for d in doc_ids])
            packets.append(row | dict(docs=doc_ids,features=np.column_stack((x,c)).tolist(),
                                       residual=residual.tolist()))
        fingerprints[domain]={"run":file_sha(run),"topics":file_sha(topics),"corpus":file_sha(corpus)}
        costs[domain]=dict(unique_documents=len(dv),characters=chars,seconds=perf_counter()-begin)
        print(domain,len(packets),flush=True)
    save(args.output,dict(rows=packets,sha256=digest(packets),source_hashes=fingerprints,
                          guidance=file_sha(guidance),costs=costs,wall_seconds=perf_counter()-start,
                          cpu_seconds=process_time()-cpu))


def matrices(row):
    x = np.asarray(row["features"],dtype=np.float32)
    residual=np.asarray(row["residual"],dtype=np.float32)
    # Position 30 and 200 deep candidates. Position 1–29 is immutable.
    candidates=x[HEAD:]
    difference=candidates[1:]-candidates[0]
    context=np.column_stack((difference,residual[HEAD+1:]-residual[HEAD]))
    return candidates, difference, context


def fit(kind, rows, gold):
    domains=Counter(r["domain"] for r in rows)
    pieces, labels, weights = [], [], []
    for row in rows:
        x=matrices(row)[kind]
        relevant=gold[row["domain"]][row["qid"]]
        y=np.asarray([d in relevant for d in row["docs"]],dtype=np.int8)
        pool=y[HEAD:]
        labels.extend(pool if kind==0 else pool[1:]-pool[0])
        gain=ideal(int(y[:HEAD].sum())+1,len(relevant))-ideal(int(y[:HEAD].sum()),len(relevant))
        scale=min(10*gain+0.1,2) if kind else 1
        weights.extend([scale/(domains[row["domain"]]*len(x))]*len(x))
        pieces.append(x)
    x=np.concatenate(pieces)
    w=np.asarray(weights,dtype=float)
    w/=w.mean()
    scaler=StandardScaler().fit(x,sample_weight=w)
    model=LogisticRegression(C=1,max_iter=300).fit(scaler.transform(x),labels,sample_weight=w)
    return scaler,model


def candidate_values(kind, fitted, row):
    scaler,model=fitted
    probabilities=model.predict_proba(scaler.transform(matrices(row)[kind]))
    if kind==0:
        rel=probabilities[:,list(model.classes_).index(1)]
        values=rel[1:]-rel[0]
    else:
        values=probabilities @ model.classes_
    return values


def predicted(kind, fitted, row):
    values = candidate_values(kind, fitted, row)
    i=int(np.argmax(values))
    return row["docs"][HEAD+1+i],float(values[i])


def fold_quotas(sizes):
    total=sum(sizes.values())
    budget=ceil(total/10)
    parts={f:divmod(budget*n,total) for f,n in sizes.items()}
    quotas={f:q for f,(q,_) in parts.items()}
    extra=sorted(parts,key=lambda f:(-parts[f][1],f))[:budget-sum(quotas.values())]
    for f in extra:
        quotas[f]+=1
    return quotas


def freeze(args):
    start,cpu=perf_counter(),process_time()
    packet=load(args.features)
    rows=packet["rows"]
    if digest(rows)!=packet["sha256"]:
        raise ValueError("Candidate training features changed")
    subsets={fold:[r for r in rows if r["fold"]==fold] for fold in (0,1,2)}
    paths={d:args.data/d/"qrels_train.txt" for d in DOMAINS}
    gold={d:load_qrels(p) for d,p in paths.items()}
    predictions,train_cost={},{}
    with threadpool_limits(limits=2):
        for fold, held in subsets.items():
            train=[r for f,items in subsets.items() if f!=fold for r in items]
            if {r["component"] for r in held} & {r["component"] for r in train}:
                raise ValueError("Held and fitting questions share evidence")
            begin=perf_counter()
            fitted=[fit(i,train,gold) for i in range(3)]
            train_cost[fold] = dict(seconds=perf_counter()-begin,train=len(train),held=len(held),
                                    parameters=[m.coef_.tolist() for _,m in fitted])
            for r in held:
                predictions[key(r)]=dict(qid=r["qid"],domain=r["domain"],component=r["component"],fold=fold,
                    docs=r["docs"], proposals={arm:predicted(i,fitted[i],r) for i,arm in enumerate(POLICIES[:3])})
    groups=defaultdict(list)
    for r in predictions.values():
        groups[r["domain"]].append(r)
    for group in groups.values():
        folds=defaultdict(list)
        for r in group:
            folds[r["fold"]].append(r)
        quotas=fold_quotas({f:len(items) for f,items in folds.items()})
        for fold,items in folds.items():
            chosen={a:{r["qid"] for r in sorted(items,key=lambda r:(-r["proposals"][a][1],r["qid"]))[:quotas[fold]]}
                    for a in POLICIES[:3]}
            for r in items:
                r["edits"]={a:r["proposals"][a][0] if r["qid"] in ids else None for a,ids in chosen.items()}
                r["edits"]["pointwise_same_queries"]=r["proposals"]["pointwise"][0] if r["edits"]["context_swap"] else None
    out=list(predictions.values())
    save(args.output,dict(rows=out,sha256=digest(out),feature_sha256=file_sha(args.features),
                          judges={d:file_sha(p) for d,p in paths.items()},fit=train_cost,
                          wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu))


def score(args):
    start=perf_counter()
    packet=load(args.predictions)
    if packet["sha256"]!=digest(packet["rows"]):
        raise ValueError("Frozen substitutions changed")
    paths={d:args.data/d/"qrels_train.txt" for d in DOMAINS}
    if {d:file_sha(p) for d,p in paths.items()}!=packet["judges"]:
        raise ValueError("Judgment version changed")
    gold={d:load_qrels(p) for d,p in paths.items()}
    groups=defaultdict(list)
    rows=[]
    for r in packet["rows"]:
        d,q=key(r)
        relevant=gold[d][q]
        docs=r["docs"]
        if len(set(docs))!=230:
            raise ValueError("The frozen reader access changed")
        protected=sum(doc in relevant for doc in docs[:HEAD])
        victim=docs[HEAD] in relevant
        prior=ideal(protected+victim,len(relevant))
        values={}
        for arm,candidate in r["edits"].items():
            if candidate and candidate not in docs[HEAD+1:]:
                raise ValueError("Non-deep admission")
            added=candidate in relevant
            lost=int(bool(candidate) and victim)
            values[arm]=dict(edit=bool(candidate),hit=added,loss=lost,
                             delta=ideal(protected+victim-lost+added,len(relevant))-prior)
        best=bool(relevant.intersection(docs[HEAD+1:]))
        groups[d].append(len(rows))
        rows.append(dict(domain=d,qid=q,component=r["component"],fold=r["fold"],baseline=prior,
                         oracle=ideal(protected+best,len(relevant))-prior,values=values))
    def macro(values):
        return mean(mean(values[i] for i in group) for group in groups.values())
    def values(arm):
        return np.asarray([r["values"][arm]["delta"] for r in rows])
    stats={}
    upper=[]
    for group in groups.values():
        by_fold=defaultdict(list)
        for i in group:
            by_fold[rows[i]["fold"]].append(i)
        quotas=fold_quotas({f:len(ids) for f,ids in by_fold.items()})
        domain_upper=0
        for f,ids in by_fold.items():
            quota=quotas[f]
            if any(sum(rows[i]["values"][a]["edit"] for i in ids)!=quota for a in POLICIES):
                raise ValueError("Policies differ in their exact fold and domain edit budget")
            domain_upper+=sum(sorted((rows[i]["oracle"] for i in ids),reverse=True)[:quota])
        upper.append(domain_upper/len(group))
    baseline=macro([r["baseline"] for r in rows])
    for arm in POLICIES:
        stats[arm]=dict(delta=macro(values(arm)),oracle30=baseline+macro(values(arm)),
                        edited=sum(r["values"][arm]["edit"] for r in rows),
                        deep_positives=sum(r["values"][arm]["hit"] for r in rows),
                        positives_lost=sum(r["values"][arm]["loss"] for r in rows))
    contrasts=[("context_swap","pointwise"),("context_swap","swap"),
               ("context_swap","pointwise_same_queries")]
    d=np.column_stack([*(values(a)-values(b) for a,b in contrasts),*(values(a) for a in POLICIES)])
    result=paired_intervals(rows,[np.asarray(v) for v in groups.values()],d,list(groups),
        [*(f"{a}_vs_{b}" for a,b in contrasts),*(f"{a}_vs_no_edit" for a in POLICIES)],
        [r["component"] for r in rows])
    save(args.output,dict(stats=stats,baseline=baseline,oracle_gain=mean(upper),paired=result,
                          rows=rows,predictions_sha256=file_sha(args.predictions),seconds=perf_counter()-start))
    print(baseline,mean(upper),stats,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    stages=cli.add_subparsers(dest="stage",required=True)
    for name,extras in (("build",("runs","archive")),("freeze",("features",)),("score",("predictions",))):
        sub=stages.add_parser(name)
        for k in ("data","output",*extras):
            sub.add_argument("--"+k,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    {"build":build,"freeze":freeze,"score":score}[args.stage](args)


if __name__=="__main__":
    main()
