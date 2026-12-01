"""Reserve, retrieve and grade a domain-held-out adapter's frozen external two-probe pools."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_ordinary_nominations import launch, scan_ids
from confirm_reference_scale import file_hash, load, write
from eval_balanced_evidence_pairs import external
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from test_two_probe_recall import build_probes, search
from trace_external_evidence_chain import support_roles


def reserve(root, work):
    repo = Path(__file__).resolve().parents[1]
    assert not (work / "reservation.json").exists()
    source = root / "data/external_evidence_20261129"
    _, items = external(source, "musique", 10000)
    published = repo/"results/analysis/two_probe_external_reservation_20261202.json"
    if published.exists():
        plan = load(published)
        assert file_hash(source/"musique-dev.jsonl")==plan["source_sha256"]
        by_qid = {r["qid"]:r for r in items}
        rows = []
        for g, group in plan["groups"].items():
            for q in group["qids"]:
                assert by_qid[q]["group"]==g
                rows.append(dict(dataset="musique",domain=g,qid=q,query=by_qid[q]["query"],size="external"))
        assert digest(rows)==plan["query_sha256"]
        work.mkdir(parents=True, exist_ok=True)
        save(work/"queries.private.json.gz", dict(rows=rows, query_sha256=digest(rows)))
        write(work/"reservation.json",plan)
        return
    seen, scanned = scan_ids(repo, root)
    grouped = defaultdict(list)
    for r in items:
        grouped[r["group"]].append(r)
    plan = load(root/"experiments/query-data-coverage-20261130/confirmation/musique/transfer-plan.json")
    skip = {"2-hop":700, "3-hop":700, "4-hop":max(401, plan["last_examined_position_per_group"]["4-hop"])}
    old = root / "experiments/ordinary-nomination-confirmation-20261201"
    seen["musique"].update(load(old/"reservation.json")["datasets"]["musique"]["qids"])
    def norm(r):
        return " ".join(r["query"].casefold().split())
    used = {norm(r) for r in items if r["qid"] in seen["musique"]}
    used.update(norm(r) for g, n in skip.items() for r in grouped[g][:n])
    rows, audit = [], {}
    for g, n in skip.items():
        cap = 96 if g == "4-hop" else 64
        available = []
        for pos, r in enumerate(grouped[g][n:],n+1):
            if r["qid"] in seen["musique"] or norm(r) in used:
                continue
            used.add(norm(r))
            available.append((pos,r))
        selected = available[:cap]
        for _,r in selected:
            rows.append(dict(dataset="musique",domain=g,qid=r["qid"],query=r["query"],size="external"))
        audit[g] = dict(source=len(grouped[g]),skip=n,available=len(available),requested=cap,
                        positions=[p for p,_ in selected],qids=[r["qid"] for _,r in selected])
    work.mkdir(parents=True, exist_ok=True)
    save(work/"queries.private.json.gz", dict(rows=rows,query_sha256=digest(rows)))
    write(work/"reservation.json",dict(groups=audit,query_sha256=digest(rows),source_sha256=file_hash(source/"musique-dev.jsonl"),
                                      scanned_files=scanned, corpus_sha256=plan["corpus_sha256"]))
    print({g:(v["source"],v["available"],len(v["qids"])) for g,v in audit.items()},flush=True)


def pools(ids, ranked, hits):
    base = [ids[j] for j in ranked[:100]]
    original = set(base)
    arms = {"base":base}
    streams = {"dense":[ids[j] for j in ranked[100:120]]}
    for name, branches in (("disagreement",(0,1)),("centroid",(2,3)),("random",(4,5)),("one_centroid",(2,))):
        stream = list(dict.fromkeys(ids[j] for j in hits[list(branches)].T.flat))
        streams[name] = stream
        arms[name] = list(dict.fromkeys(base[:80]+stream))[:100]
    kept = [d for d in arms["disagreement"] if d in original]
    for name in ("dense","centroid","random"):
        additions = [k for k in streams[name] if k not in original][:100-len(kept)]
        arms["matched_"+name] = kept+additions
        assert original-set(arms["matched_"+name]) == original-set(arms["disagreement"])
    assert all(len(v)==len(set(v))==100 and v[:80]==base[:80] for v in arms.values())
    return arms


def predict(root, work, out):
    prev = root/"experiments/ordinary-nomination-confirmation-20261201"
    reserved = load(work/"queries.private.json.gz")
    plan = load(work/"reservation.json")
    assert digest(reserved["rows"]) == reserved["query_sha256"] == plan["query_sha256"]
    checkpoint=root/"experiments/query-data-coverage-20261130/seed431/large-transfer-e8.pt"
    if reserved["rows"] and not (work/"encoder/summary.json").exists():
        launch("encode_fixed_query_adapters.py","--inputs",work/"queries.private.json.gz",
               "--model",root/"models/mxbai-embed-large-v1","--output",work/"encoder",
               "--adapter","adapted="+str(checkpoint),"--gpu-fraction",".35")
    result, costs = [], {}
    for ds, cohort in (("musique","replay"),("multihop_news","replay"),("musique","prospective")):
        if cohort=="prospective" and not reserved["rows"]:
            continue
        folder = prev/ds if cohort=="replay" else work
        profile=load(folder/"encoder/summary.json")
        assert profile["checkpoint_sha256"]["adapted"]==file_hash(checkpoint)
        rows=profile["queries"]
        if cohort=="prospective":
            assert profile["query_sha256"]==plan["query_sha256"]
        vectors=np.load(folder/"encoder/vectors-adapted.npy")
        study=root/"experiments/query-data-coverage-20261130/confirmation"/ds
        corpus_path=study/"data/track1_tempo"/ds/"documents.jsonl"
        assert file_hash(corpus_path)==load(study/"transfer-plan.json")["corpus_sha256"]
        with corpus_path.open(encoding="utf8") as stream:
            ids=[json.loads(l)["id"] for l in stream]
        corpus=np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
        t=perf_counter()
        ranked=np.argsort(-(vectors@corpus.T),axis=1,kind="stable")[:,:120]
        baseline_s=perf_counter()-t
        if cohort=="replay":
            old=load(folder/"input.private.json.gz")["rows"]
            assert len(old)==len(rows)
            assert all(q["qid"]==r["qid"] and r["docs"]==[ids[j] for j in order[:100]] for q,r,order in zip(rows,old,ranked,strict=True))
        t=perf_counter()
        probes=np.array([build_probes(r,vec.astype(float),corpus[order[:5]].astype(float)) for r,vec,order in zip(rows,vectors,ranked,strict=True)])
        hits=search(corpus,probes.reshape(-1,corpus.shape[1]),120).reshape(len(rows),6,120)
        research_seconds=perf_counter()-t
        t=perf_counter()
        # Replay the two probes alone. Construction includes the cheap control directions.
        pair=[u for r,v,b in zip(rows,vectors,ranked,strict=True) for u in build_probes(r,v.astype(float),corpus[b[:5]].astype(float))[:2]]
        twice=search(corpus,pair,120).reshape(len(rows),2,120)
        deployed_pools=[list(dict.fromkeys([*[ids[i] for i in b[:80]],*[ids[j] for j in h.T.flat]]))[:100] for b,h in zip(ranked,twice,strict=True)]
        two_seconds=perf_counter()-t
        for r,b,h,dp in zip(rows,ranked,hits,deployed_pools,strict=True):
            arms=pools(ids,b,h)
            assert arms["disagreement"]==dp
            result.append(dict(dataset=ds,domain=r["domain"],qid=r["qid"],cohort=cohort,pools=arms))
        costs[ds+"/"+cohort]=dict(n=len(rows), baseline_search_seconds=baseline_s, two_probes_seconds=two_seconds,
                                  research_probes_seconds=research_seconds, encoder=profile["query_profiles"]["adapted"],
                                  checkpoint_sha256=profile["checkpoint_sha256"]["adapted"], gpu=profile["gpu"])
    save(out,dict(rows=result,sha256=digest(result),costs=costs,reservation=plan))


def grade(root, frozen, out):
    p=load(frozen)
    assert p["sha256"]==digest(p["rows"])
    source=root/"data/external_evidence_20261129"
    selected={r["qid"] for r in p["rows"] if r["dataset"]=="musique"}
    roles={}
    with (source/"musique-dev.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            r=json.loads(line)
            if r["id"] in selected:
                roles[r["id"]]=support_roles(r)
    obs=defaultdict(lambda:defaultdict(list))
    raw=[]
    for ds in ("musique","multihop_news"):
        rows=[r for r in p["rows"] if r["dataset"]==ds]
        gold=label_bank(rows,None,source,ds)
        for r in rows:
            d,q=r["domain"],r["qid"]
            panel=ds+"/"+r["cohort"]+("/4-hop" if d=="4-hop" else "")
            g=gold[d,q]
            base=set(r["pools"]["base"])
            values={}
            for arm,seq in r["pools"].items():
                pool=set(seq)
                m=dict(recall=len(g&pool)/len(g), complete=int(g<=pool), gained=len(g&(pool-base)),
                       lost=len(g&(base-pool)), outsiders=len(pool-base))
                if ds=="musique":
                    br,fin=roles[q]
                    assert br|fin==g and br and fin
                    m.update(bridge=len(pool&br)/len(br),terminal=len(pool&fin)/len(fin))
                    m["bridge_minus_terminal"]=m["bridge"]-m["terminal"]
                values[arm]=m
            for arm,scores in values.items():
                for key,v in scores.items():
                    obs[panel][arm+"/"+key].append((d,q+"_single",v))
                    obs[panel]["disagreement_minus_"+arm+"/"+key].append((d,q+"_single",values["disagreement"][key]-v))
                    if arm == "one_centroid":
                        obs[panel]["one_centroid_minus_base/"+key].append((d,q+"_single",v-values["base"][key]))
            raw.append(dict(dataset=ds,domain=d,qid=q,panel=panel,metrics=values))
    panels={name:{k:bootstrap(rows) for k,rows in data.items()} for name,data in obs.items()}
    save(out,dict(rows=raw,sha256=p["sha256"],costs=p["costs"],panels=panels))
    for name,metrics in panels.items():
        print(name,metrics["base/recall"]["point"],metrics["disagreement/recall"]["point"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("reserve","predict","grade"))
    for k in ("root","work","frozen","output"):
        parser.add_argument("--"+k,type=Path,required=k=="root")
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="reserve":
            reserve(a.root,a.work)
        elif a.stage=="predict":
            predict(a.root,a.work,a.frozen)
        else:
            grade(a.root,a.frozen,a.output)
