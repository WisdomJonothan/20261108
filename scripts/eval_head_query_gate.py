"""Separate the choice of edited queries from the choice of promoted documents."""

import argparse
from collections import Counter, defaultdict
from math import log, log2
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from eval_full_head_evidence_budget import evaluation_labels
from eval_head_pair_consistency import ARCHIVES, evidence, keys
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


NATIVE = ("reteco-183","reteco-242")
ARMS = ("calibrated","fit_margin_only","mean_layout","worst_layout","indirect_gate","pointwise")
FEATURES = ("direct_margin","worst_layout_margin","indirect_log_odds",
            "pointwise_grade_gap","joint_upstream_incumbent")


def rank_discount(slot):
    return 1-1/log2(slot+2)


def pair_score(p):
    return log(max(p["challenger"],1e-12)) - log(max(p["incumbent"],p["abstain"],1e-12))


def explicit_preference(vote, base, slot):
    pos = {d:i for i,d in enumerate(vote)}
    old,new = base[0],base[slot]
    return old in pos and new in pos and pos[old]<pos[new]


def reader_locks(archive,packet):
    joined = {}
    for panel,(_,lock_name) in ARCHIVES.items():
        path = archive/lock_name
        if file_sha(path)!=packet["manifests"][panel]["lock_sha256"]:
            raise ValueError("The archived reading lock changed")
        joined.update({keys(r | {"panel":panel}):r for r in load(path)["rows"]})
    return joined


def candidate_features(row,lock,slot,measurements):
    _,via,decision,_ = measurements
    layouts = row["probabilities"][slot-1]
    source = all(explicit_preference(lock[v],row["base"],slot) for v in ("upstream","pointwise"))
    x = [decision[slot-1],min(pair_score(v) for v in layouts.values()),via[slot-1],
         row["grades"][slot]-row["grades"][0],int(source)]
    if x[1]>x[0]+1e-10:
        raise ValueError("Worst layout margin cannot exceed the pooled margin")
    return x


def inputs(archive,packet):
    joined = reader_locks(archive,packet)
    rows = []
    for r in packet["rows"]:
        slot = r["slots"]["direct"]
        result = {k:r[k] for k in ("panel","domain","qid","base")} | dict(slot=slot, linked=bool(r["slots"]["linked"]))
        if slot:
            result["x"] = candidate_features(r,joined[keys(r)],slot,evidence(r["probabilities"]))
        rows.append(result)
    return rows

def verify_isolation(args,rows):
    audit_path = args.archive/"evidence_cohort_overlap_20261211.json.gz"
    older = load(audit_path)
    by_topic = {(r["domain"],str(r["qid"])):r for r in older["rows"]}
    components = []
    for name in NATIVE:
        members = [r for r in rows if r["panel"]==name]
        if len(members)!=int(name.split("-")[1]):
            raise ValueError("Native population changed")
        components.append({by_topic[r["domain"],str(r["qid"])]["component"] for r in members})
    if components[0] & components[1]:
        raise ValueError("Native training and evaluation share an evidence component")
    return file_sha(audit_path)


def fit_model(rows,labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    use = [r for r in rows if r["slot"]]
    x = np.asarray([r["x"] for r in use])
    groups = Counter(r["domain"] for r in use)
    idcg, y = [],[]
    for r in use:
        gold=labels[r["domain"],str(r["qid"])]
        idcg.append(sum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.)
        y.append(int(r["base"][r["slot"]] in gold)-int(r["base"][0] in gold))
    weights = np.asarray([1/groups[r["domain"]] for r in use])/np.asarray(idcg)
    weights /= weights.mean()
    scale = StandardScaler().fit(x,sample_weight=weights)
    z = scale.transform(x)
    with threadpool_limits(2):
        full = LogisticRegression(C=.1,max_iter=500).fit(z,y,sample_weight=weights)
        plain = LogisticRegression(C=.1,max_iter=500).fit(z[:,:1],y,sample_weight=weights)
    return scale, full, plain, dict(n=len(use),classes=dict(Counter(y)),
                                    coef=full.coef_.tolist(),intercept=full.intercept_.tolist(),
                                    center=scale.mean_.tolist(),scale=scale.scale_.tolist(),
                                    margin_only_coefficients=plain.coef_.tolist(),
                                    margin_only_intercept=plain.intercept_.tolist())


def choose(rows,fit):
    scale,full,plain,_ = fit
    groups = defaultdict(list)
    for r in rows:
        groups[r["domain"]].append(r)
    output = []
    for members in groups.values():
        candidates = [r for r in members if r["slot"]]
        quota = sum(r["linked"] for r in members)
        if quota>len(candidates):
            raise ValueError("Gate quota exceeds eligible fixed proposals")
        selected = {a:set() for a in ARMS}
        if candidates:
            x = np.asarray([r["x"] for r in candidates])
            z = scale.transform(x)
            scores = {"calibrated":full.predict_proba(z)@full.classes_,
                      "fit_margin_only":plain.predict_proba(z[:,:1])@plain.classes_,
                      "mean_layout":x[:,0],"worst_layout":x[:,1],
                      "indirect_gate":np.minimum(x[:,0],x[:,2]),"pointwise":x[:,3]}
            discount = np.asarray([rank_discount(r["slot"]) for r in candidates])
            for a,v in scores.items():
                order = np.argsort(-(v*discount),kind="stable")[:quota]
                selected[a] = {keys(candidates[i]) for i in order}
        for r in members:
            output.append({k:v for k,v in r.items() if k!="x"} |
                          dict(actions={a:keys(r) in selected[a] for a in ARMS}))
    return output


def freeze(args):
    start = perf_counter()
    packet=load(args.source)
    if digest(packet["rows"])!=packet["rows_sha256"] or len(packet["rows"])!=659:
        raise ValueError("Use the complete original 4B score bank")
    rows=inputs(args.archive,packet)
    audit=verify_isolation(args,rows)
    target={}
    for row in rows:
        target.setdefault(row["panel"],[]).append(row)
    labels={}
    for d in {r["domain"] for p in NATIVE for r in target[p]}:
        labels |= {(d,str(q)):gold for q,gold in read_native_domain(args.data_root,d).items()}
    fits={p:fit_model(target[p],labels) for p in NATIVE}
    fits["pooled_train"]=fit_model([r for p in NATIVE for r in target[p]],labels)
    routing={NATIVE[0]:NATIVE[1],NATIVE[1]:NATIVE[0],
             "musique":"pooled_train","multihop_news":"pooled_train"}
    ordered=[]
    for p, members in target.items():
        if not args.unseen_domain or p not in NATIVE:
            ordered.extend(choose(members,fits[routing[p]]))
            continue
        by_domain = defaultdict(list)
        for row in members:
            by_domain[row["domain"]].append(row)
        for domain, held in by_domain.items():
            train = [r for r in target[routing[p]] if r["domain"]!=domain]
            name = f"{routing[p]}/without-{domain}"
            fits[name] = fit_model(train,labels)
            ordered.extend(choose(held,fits[name]))
    save(args.output,dict(rows=ordered,rows_sha256=digest(ordered),fit={p:f[3] for p,f in fits.items()},
                          routing=routing,unseen_domain=args.unseen_domain,source_sha256=file_sha(args.source),manifests=packet["manifests"],
                          support_audit_sha256=audit,freeze_seconds=perf_counter()-start))
    print("Frozen",len(ordered),"fixed-proposal decisions; estimators", {p:f[3]["classes"] for p,f in fits.items()},flush=True)


def read_native_domain(data_root, domain):
    from official.scorer import load_qrels

    return load_qrels(data_root/domain/"qrels_train.txt")


def summarize(panel,rows,labels,corpus_hash):
    data, clusters, groups = [],[],defaultdict(list)
    for r in rows:
        d,q = r["domain"],str(r["qid"])
        gold = labels[d,q]
        base = r["base"]
        new = base.copy()
        slot = r["slot"]
        new[0],new[slot] = new[slot],new[0]
        before,after = ndcg_at_k(base,gold),ndcg_at_k(new,gold)
        effect = after-before
        if slot==0 and any(r["actions"].values()):
            raise ValueError("Policy tried to change a query without a fixed proposal")
        vals={a:after if r["actions"][a] else before for a in ARMS}
        support = ["doc:"+x for x in sorted(gold)]
        if panel in NATIVE:
            support.append("family:"+q.rsplit("_",1)[0])
        clusters.append(dict(corpus_sha256=corpus_hash or d,positive_ids=support))
        groups[d].append(len(data))
        data.append(dict(domain=d,qid=q,scores={"base":before} | vals,eligible=bool(slot),effect=effect,
                         actions=r["actions"],linked=r["linked"]))
    by = [np.asarray(g) for g in groups.values()]
    contrasts = ("mean_layout","worst_layout","fit_margin_only","indirect_gate","base")
    names = [f"calibrated_vs_{b}" for b in contrasts]
    matrix = np.asarray([[r["scores"]["calibrated"]-r["scores"][b] for b in contrasts] for r in data])
    paired=paired_intervals(clusters,by,matrix,list(groups),names)

    def macro(get):
        return mean(mean(get(data[i]) for i in g) for g in by)

    quotas = [sum(data[i]["linked"] for i in g) for g in by]
    for a in ARMS:
        if any(sum(data[i]["actions"][a] for i in g)!=quota for quota,g in zip(quotas,by,strict=True)):
            raise ValueError("Query edit budgets must match within every domain")
    max_gain = [sum(sorted([data[i]["effect"] for i in g if data[i]["eligible"]],reverse=True)[:quota])/len(g)
                for quota,g in zip(quotas,by,strict=True)]
    stats = {a:dict(edited=sum(quotas),corrected=sum(r["actions"][a] and r["effect"]>1e-12 for r in data),
                    lost=sum(r["actions"][a] and r["effect"] < -1e-12 for r in data)) for a in ARMS}
    return dict(n=len(data),counts=stats,oracle=mean(max_gain),scores={a:macro(lambda r:r["scores"][a]) for a in
                ("base",*ARMS)},intervals=paired,rows=data)



def candidate_frontier(rows,original,labels):
    """Keep exact domain quotas while opening one eligibility constraint at a time."""
    names = ("fixed","positive_direct","both_on_eligible","both_on_all")
    by = defaultdict(list)
    for r in rows:
        source = original[keys(r)]
        if r["base"]!=source["base"] or r["slot"]!=source["slots"]["direct"]:
            raise ValueError("Oracle candidate provenance changed")
        gold=labels[r["domain"],str(r["qid"])]
        base=r["base"]
        norm=sum(1/log2(i+2) for i in range(min(10,len(gold)))) or 1.
        gains=[rank_discount(i)*(int(base[i] in gold)-int(base[0] in gold))/norm for i in (1,2)]
        direct=evidence(source["probabilities"])[2]
        allowed=[v for v,m in zip(gains,direct,strict=True) if m>0]
        options={"both_on_all":max(gains)}
        if r["slot"]:
            options.update(fixed=gains[r["slot"]-1],positive_direct=max(allowed),
                           both_on_eligible=max(gains))
        by[r["domain"]].append((r["linked"],options))
    domains = {}
    for d,group in by.items():
        quota=sum(edited for edited,_ in group)
        domains[d]={}
        for a in names:
            available=sorted((r[a] for _,r in group if a in r),reverse=True)
            if len(available)<quota:
                raise ValueError("Oracle lacks enough eligible queries for the exact budget")
            domains[d][a]=sum(available[:quota])/len(group)
    macro={a:mean(r[a] for r in domains.values()) for a in names}
    if any(macro[a]>macro[b]+1e-12 for a,b in zip(names,names[1:])):
        raise ValueError("Relaxing the action set reduced the oracle")
    return dict(macro=macro,domains=domains)


def score(args):
    begin=perf_counter()
    packet=load(args.predictions)
    if digest(packet["rows"])!=packet["rows_sha256"]:
        raise ValueError("Frozen gates changed")
    by=defaultdict(list)
    for r in packet["rows"]:
        by[r["panel"]].append(r)
    original = None
    if args.source:
        if file_sha(args.source)!=packet["source_sha256"]:
            raise ValueError("Use the same paired evidence archive for the oracle extension")
        original = {keys(row):row for row in load(args.source)["rows"]}
    outcomes={}
    for p,rows in by.items():
        meta=packet["manifests"][p]
        labels = evaluation_labels(dict(panel=p,rows=rows,rows_sha256=digest(rows),**meta),
                                   argparse.Namespace(archive=args.archive,data_root=args.data_root if p in NATIVE else args.external))
        outcomes[p]=summarize(p,rows,labels,meta["corpus_sha256"])
        if original is not None:
            bounds=candidate_frontier(rows,original,labels)
            if abs(bounds["macro"]["fixed"]-outcomes[p]["oracle"])>1e-12:
                raise ValueError("The fixed-entrant oracle failed independent replay")
            outcomes[p]["oracle_frontier"]=bounds
        print(p,outcomes[p]["scores"],outcomes[p].get("oracle_frontier",{}).get("macro"),flush=True)
    save(args.output,dict(panels=outcomes, prediction_sha256=file_sha(args.predictions),
                          cost=dict(prediction_seconds=packet["freeze_seconds"],score_seconds=perf_counter()-begin,
                                    model_calls=0,prompt_tokens=0,gpu_seconds=0,paid_api_calls=0)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="stage",required=True)
    for stage,run,params in (
        ("freeze",freeze,("source","archive","data-root")),
        ("score",score,("predictions","archive","data-root","external")),
    ):
        p=sub.add_parser(stage)
        for f in (*params,"output"):
            p.add_argument("--"+f,type=Path,required=True)
        if stage == "freeze":
            p.add_argument("--unseen-domain",action="store_true")
        else:
            p.add_argument("--source",type=Path,help="Original pair probabilities for an expanded label oracle")
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    args.run(args)


if __name__=="__main__":
    main()
