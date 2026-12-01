"""Score alternative equal-size candidate pools with the same frozen pair scorer."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_pairwise_replacement_v2 import terms
from check_head_release import label_bank
from confirm_reference_scale import load
from eval_fifth_ranker import query_text
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence
from test_deep_nominations import save
from test_support_anchors import bootstrap
from test_two_probe_recall import build_probes


def fused(dense, logits, pool, ref):
    out = np.zeros(len(pool))
    for scores in (dense, logits):
        spread = np.std(scores[ref])
        if spread > 1e-12:
            out += (scores[pool] - np.mean(scores[ref])) / spread
    return pool[np.argsort(-out, kind="stable")[:10]]


def predict(root, work, frozen, deployed=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = load(work / "two-probe.json.gz")
    assert digest(source["rows"]) == source["sha256"]
    base = root / "experiments/query-data-coverage-20261130"
    meta = load(base / "merged-vectors/summary.json")["queries"]
    index = {(r["domain"], r["qid"]):i for i,r in enumerate(meta) if r["dataset"] == "reteco"}
    queries = np.load(base / "seed431/vectors-large_e8.npy", mmap_mode="r")
    folder = work / ("two-probe-minilm-deployment" if deployed else "two-probe-minilm")
    folder.mkdir(exist_ok=True)
    model_dir = root / "models/ms-marco-MiniLM-L-6-v2"
    with (model_dir / "model.safetensors").open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    start = perf_counter()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.24)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, torch_dtype=torch.float16).eval().to("cuda")
    torch.cuda.synchronize()
    setup = perf_counter()-start
    groups = defaultdict(list)
    for r in source["rows"]:
        if deployed:
            for arm in ("base","disagreement"):
                groups[r["domain"]].append(dict(r,pools={arm:r["pools"][arm]},
                                             seed_docs=r["pools"]["base"][:5],pool_name=arm))
        else:
            groups[r["domain"]].append(r)
    profiles, all_rows = {}, []
    for d, group in sorted(groups.items()):
        path = folder / (d+".json.gz")
        signature = digest([source["sha256"], sha, d, "deploy"]) if deployed else digest([source["sha256"], sha, d])
        if path.exists():
            old = load(path)
            assert old["signature"] == signature and digest(old["rows"]) == old["rows_sha256"]
            profiles[d] = old["profile"]
            all_rows.extend(old["rows"])
            continue
        begun = perf_counter()
        directory = root / "data/track1_tempo" / d
        needed = {doc for r in group for pool in r["pools"].values() for doc in pool}
        texts, positions = {}, {}
        with (directory/"documents.jsonl").open(encoding="utf-8") as f:
            for i,line in enumerate(f):
                item = json.loads(line)
                if item["id"] in needed:
                    texts[item["id"]] = item["content"]
                    positions[item["id"]] = i
            n = i+1
        assert set(texts) == needed
        corpus = np.load(root/"emb"/f"doc_emb_mxbai_{n}.npy",mmap_mode="r")
        questions = query_text(directory/"examples_train.jsonl",{r["qid"] for r in group})
        rows = []
        pairs = tokens = padded = batches = 0
        scoring = 0.
        torch.cuda.reset_peak_memory_stats()
        for r in group:
            query_start = perf_counter()
            q = questions[r["qid"]]
            short = tok.decode(tok.encode(q,add_special_tokens=False,truncation=True,max_length=96),
                               skip_special_tokens=True)
            vocab = terms(q)
            docs = list(dict.fromkeys(doc for pool in r["pools"].values() for doc in pool))
            lookup = {doc:i for i,doc in enumerate(docs)}
            passages = [evidence(texts[k],vocab,"dispersed") for k in docs]
            dense = corpus[[positions[k] for k in docs]].astype(float) @ queries[index[d,r["qid"]]].astype(float)
            tick = perf_counter()
            logits, lengths = [], []
            with torch.inference_mode():
                for j in range(0,len(docs),32):
                    seq = passages[j:j+32]
                    x = tok([short]*len(seq),seq,padding=True,truncation="only_second",
                            max_length=256,return_tensors="pt")
                    lengths.extend(x["attention_mask"].sum(1).tolist())
                    padded += x["attention_mask"].numel()
                    logits.extend(net(**x.to("cuda")).logits[:,0].float().cpu().tolist())
                    batches += 1
            scoring += perf_counter()-tick
            pairs += len(docs)
            tokens += sum(lengths)
            logits = np.asarray(logits)
            assert np.isfinite(logits).all() and np.isfinite(dense).all()
            ix = {a:np.array([lookup[k] for k in pool]) for a,pool in r["pools"].items()}
            if deployed:
                vec = queries[index[d,r["qid"]]].astype(float)
                probes = build_probes(r,vec,corpus[[positions[k] for k in r["seed_docs"]]].astype(float))
                pair_scores = corpus[[positions[k] for k in docs]].astype(float) @ np.array(probes).T
                empty = np.zeros(len(docs))
                rank = {}
                pool = ix[r["pool_name"]]
                scorers = {"original":dense,"probe":pair_scores[:,:2].max(1),
                           "centroid":pair_scores[:,2:4].max(1),"random":pair_scores[:,4:].max(1)}
                for name,scores in scorers.items():
                    rank[name] = [docs[j] for j in fused(scores,logits,pool,pool)]
                for name,scores in (("ce",logits),("dense",dense),("probe_only",scorers["probe"])):
                    rank[name] = [docs[j] for j in fused(scores,empty,pool,pool)]
                rows.append({k:r[k] for k in ("domain","qid","size","pool_name")}|dict(
                    ranks=rank, tokens=sum(lengths),pairs=len(docs),seconds=perf_counter()-query_start))
                continue
            ranks, logical = {}, {}
            for arm, pool in ix.items():
                for mode, ref in (("joint",pool),("fixed",ix["base"])):
                    ranks[arm+"/"+mode] = [docs[j] for j in fused(dense,logits,pool,ref)]
                logical[arm] = sum(lengths[j] for j in pool)
            rows.append({k:r[k] for k in ("domain","qid","size")}|dict(ranks=ranks, logical_tokens=logical))
        profile = dict(queries=len(rows),inputs=pairs,tokens=tokens,padded_tokens=padded,batches=batches,
                       score_seconds=scoring,total_seconds=perf_counter()-begun,
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        save(path,dict(signature=signature,rows_sha256=digest(rows),rows=rows,profile=profile))
        all_rows.extend(rows)
        profiles[d] = profile
        print(d, profile, flush=True)
    assert len(all_rows) == (866 if deployed else 433)
    save(frozen,dict(rows=all_rows,sha256=digest(all_rows),profiles=profiles,source=source["sha256"],
                     model_sha256=sha,setup_seconds=setup,gpu=torch.cuda.get_device_name()))


def grade(root, work, frozen, out):
    packet, src = load(frozen), load(work/"two-probe.json.gz")
    assert digest(packet["rows"]) == packet["sha256"] and digest(src["rows"]) == packet["source"]
    source = {(r["domain"],r["qid"]):r["pools"] for r in src["rows"]}
    gold = label_bank(packet["rows"],root/"data/track1_tempo",None,"reteco")
    groups = defaultdict(lambda:defaultdict(list))
    for r in packet["rows"]:
        d,q,n = r["domain"],r["qid"],r["size"]
        g, pools = gold[d,q], source[d,q]
        ranks = r["ranks"]
        scores = {a:ndcg_at_k(seq,g,10) for a, seq in ranks.items()}
        values = dict(scores)
        for a,pool in pools.items():
            values[a+"/oracle"] = ndcg_at_k([k for k in pool if k in g],g,10)
            values[a+"/tokens"] = r["logical_tokens"][a]
            values["vs_"+a] = scores["disagreement/joint"]-scores[a+"/joint"]
        base, new = set(pools["base"]), set(pools["disagreement"])
        discount = 1/np.log2(np.arange(2,12))
        idcg = discount[:min(10,len(g))].sum()
        def mass(rank, subset):
            return sum(w for w,k in zip(discount,ranks[rank],strict=True) if k in subset and k in g)/idcg
        values["added"] = mass("disagreement/fixed",new-base)
        values["lost"] = -mass("base/joint",base-new)
        values["survivors"] = mass("disagreement/fixed",base&new)-mass("base/joint",base&new)
        values["rescaling"] = scores["disagreement/joint"]-scores["disagreement/fixed"]
        assert abs(sum(values[k] for k in ("added","lost","survivors","rescaling"))-values["vs_base"])<1e-9
        for k,v in values.items():
            groups[n][k].append((d,q,v))
    panels = {n:{k:bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    gate = all(m[k]["point"]>0 for m in panels.values() for k in ("vs_base","vs_centroid"))
    gate &= max(m["vs_base"]["point"] for m in panels.values())>=.005
    save(out, {k:v for k,v in packet.items() if k!="rows"}|dict(panels=panels,eligible=gate))
    print({n:m["vs_base"]["point"] for n,m in panels.items()},gate)


def grade_deployment(root, work, frozen, out):
    p = load(frozen)
    assert digest(p["rows"]) == p["sha256"]
    archive = load(work/"two-probe.json.gz")
    previous = load(work/"two-probe-ranked.json.gz")
    assert p["source"] == digest(archive["rows"]) == previous["source"]
    assert previous["sha256"] == digest(previous["rows"])
    prior = {(r["domain"],r["qid"]):r["ranks"] for r in previous["rows"]}
    base = {(r["domain"],r["qid"]):set(r["pools"]["base"]) for r in archive["rows"]}
    gold = label_bank(p["rows"],root/"data/track1_tempo",None,"reteco")
    by_query = defaultdict(dict)
    for r in p["rows"]:
        by_query[r["size"],r["domain"],r["qid"]][r["pool_name"]] = r
    assert len(by_query)==433
    groups=defaultdict(lambda:defaultdict(list))
    for (n,d,q), pair in by_query.items():
        g = gold[d,q]
        values = {}
        for a,r in pair.items():
            for policy, seq in r["ranks"].items():
                values[a+"/"+policy] = ndcg_at_k(seq,g,10)
                values[a+"/"+policy+"_incoming_hit"] = int(bool((set(seq)-base[d,q]) & g))
            values[a+"/batch_order_change"] = int(r["ranks"]["original"] != prior[d,q][a+"/joint"])
            values[a+"/batch_score_delta"] = values[a+"/original"]-ndcg_at_k(prior[d,q][a+"/joint"],g,10)
            values[a+"/seconds"] = r["seconds"]
            values[a+"/tokens"] = r["tokens"]
        values["integrated"] = values["disagreement/probe"]-values["base/original"]
        values["same_pool"] = values["disagreement/probe"]-values["disagreement/original"]
        values["interaction"] = values["same_pool"]-(values["base/probe"]-values["base/original"])
        for c in ("centroid","random","ce"):
            values["vs_"+c] = values["disagreement/probe"]-values["disagreement/"+c]
        for k,v in values.items():
            groups[n][k].append((d,q,v))
    panels = {n:{k:bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    gate = all(m[k]["point"]>0 for m in panels.values()
               for k in ("integrated","same_pool","disagreement/probe_incoming_hit"))
    save(out,{k:v for k,v in p.items() if k!="rows"}|dict(panels=panels,eligible=gate))
    print({n:(m["integrated"]["point"],m["same_pool"]["point"]) for n,m in panels.items()},gate)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("predict","grade","deployment","grade-deployment"))
    for name in ("root","work","frozen","output"):
        p.add_argument("--"+name,type=Path,required=name!="output")
    args=p.parse_args()
    with threadpool_limits(limits=2):
        if args.stage in ("predict","deployment"):
            predict(args.root,args.work,args.frozen,args.stage=="deployment")
        elif args.stage=="grade-deployment":
            grade_deployment(args.root,args.work,args.frozen,args.output)
        else:
            grade(args.root,args.work,args.frozen,args.output)
