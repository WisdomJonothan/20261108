"""Audit the 328 remaining History questions and freeze ungraded retrieval pools."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from benchmark_pairwise_replacement_v2 import strip_html
from confirm_reference_scale import file_hash, load
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_two_probe_recall import build_probes, search
from train_step_query_adapter import HELD


def normalized(text):
    return " ".join(re.findall(r"\w+",unicodedata.normalize("NFKC",text).casefold()))


def audit(root,work,manifest):
    from transformers import AutoTokenizer
    from train_step_query_adapter import PREFIX

    repo=Path(__file__).resolve().parents[1]
    base=root/"experiments/query-data-coverage-20261130"
    old={}
    for n in (450,242,191):
        p=load(repo/f"results/analysis/fifth_ranker_{n}_20261127.json.gz")
        for r in p["per_query"]:
            k=r["domain"],r["qid"]
            assert k not in old
            old[k]=n
    rows=[]
    for f in sorted((root/"data/track1_tempo").glob("*/examples_train.jsonl")):
        for line in f.read_text(encoding="utf8").splitlines():
            obj=json.loads(line)
            qid=obj["id"]
            s=obj["query"]
            title=normalized(strip_html(s.partition("\n")[0]))
            clean=" ".join(strip_html(s).split())
            d=f.parent.name
            rows.append(dict(domain=d,qid=qid,query=clean,raw_query=s,title=title,text=normalized(clean),
                             family=qid.rsplit("_",1)[0],group=old.get((d,qid),328)))
    assert len(rows)==1211 and len({(r["domain"],r["qid"]) for r in rows})==1211
    rows.sort(key=lambda r:(r["domain"],r["qid"]))
    sets={n:np.array([i for i,r in enumerate(rows) if r["group"]==n]) for n in (450,242,191,328)}
    assert all(len(v)==n for n,v in sets.items())
    assert {rows[i]["domain"] for i in sets[328]}=={"history"}
    earlier={}
    for k,f,field in [
        ("evidence_163","reteco_evidence_confirmation_lock_20261129","manifest"),
        ("exchange_165","reteco_history_exchange_20261129","manifest"),
        ("date_window_86","event_date_window_history_20261127","per_query")]:
        previous=load(repo/f"results/analysis/{f}.json.gz")
        earlier[k]={r["qid"] for r in previous[field]}
    assert len(earlier["evidence_163"])==163 and len(earlier["exchange_165"])==165
    assert earlier["evidence_163"].isdisjoint(earlier["exchange_165"])
    assert earlier["evidence_163"] | earlier["exchange_165"] == {rows[i]["qid"] for i in sets[328]}
    metadata=load(base/"prepared/prepared.json.gz")
    fitted={(r["domain"],r["qid"]) for r in metadata["fit_rows"]}
    folds={}
    for name in ("0","1","transfer"):
        profile=load(base/f"seed431/large-{name}-e8.json")
        available={k for k in fitted if name=="transfer" or k[0] not in HELD[int(name)]}
        assert len(available)==profile["unique_questions_seen"]==profile["fit_questions_available"]
        assert Counter(d for d,_ in available)==profile["unique_questions_by_domain"]
        folds[name]=available
    bank=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),dtype=np.float32).fit_transform(r["text"] for r in rows)
    sim=(bank[sets[328]]@bank.T).toarray()
    summary=Counter()
    listed=[]
    for j,i in enumerate(sets[328]):
        r=rows[i]; domains,rid=r["domain"],r["qid"]
        sim[j,i]=-1
        member={k:(domains,rid) in options for k,options in folds.items()}
        summary.update("fit/"+k for k,v in member.items() if v)
        flags=[k for k,e in earlier.items() if rid in e]
        summary.update("prior/"+k for k in flags)
        neighbors={}
        for n,ix in sets.items():
            targets=ix[ix!=i]
            top=int(targets[np.argmax(sim[j,targets])])
            scored=rows[top]
            match=lambda key: any(rows[t][key]==r[key] and (key!="family" or rows[t]["domain"]==domains) for t in targets)
            obs=dict(nearest_domain=scored["domain"],nearest_qid=scored["qid"],cosine=float(sim[j,top]),
                     exact_text=match("text"),exact_title=match("title"),family_overlap=match("family"),
                     high_similarity=bool(sim[j,top]>=.85))
            for k in ("exact_text","exact_title","family_overlap","high_similarity"):
                summary[f"{n}/{k}"]+=int(obs[k])
            neighbors[n]=obs
        listed.append(dict(domain=domains,qid=rid,family=r["family"],text_sha256=digest(r["text"]),
                           query_sha256=digest(r["query"]),title_sha256=digest(r["title"]),
                           folds=member,prior=flags,neighbors=neighbors))
    assert all(not r["folds"]["0"] for r in listed)
    work.mkdir(parents=True,exist_ok=True)
    # The first new vectors are compared to old held-History query vectors as provenance sentinels.
    history_refs=[rows[i] for i in sets[242] if rows[i]["domain"]=="history"][:16]
    request=[{k:r[k] for k in ("domain","qid")}|dict(query=r["raw_query"],dataset="reteco",size=r["group"])
             for r in history_refs+[rows[i] for i in sets[328]]]
    archived_text={(r["domain"],r["qid"]):r["query"] for r in metadata["fit_rows"]+metadata["queries"]
                   if r.get("dataset","reteco")=="reteco"}
    for r in request:
        key=r["domain"],r["qid"]
        if key in archived_text:
            assert r["query"]==archived_text[key]
    save(work/"questions.private.json.gz",dict(rows=request,query_sha256=digest(request)))
    ce_groups=root/"results/ce_train_groups_history.jsonl"
    qid_pattern=re.compile(r'"qid"\s*:\s*"([^"]+)"')
    with ce_groups.open(encoding="utf8") as stream:
        grouped={qid_pattern.search(line).group(1) for line in stream}
    validation=load(repo/"results/val_qids_e2.json")
    seen={r["qid"] for r in listed}
    excluded=set(validation["exclude"]["history"])
    ce=dict(train_pool=sorted(seen & (grouped-excluded)),excluded=sorted(seen&excluded),
            evaluated=sorted(seen & set(validation["eval"]["history"])),no_group=sorted(seen-grouped),
            groups_sha256=file_hash(ce_groups),split_sha256=file_hash(repo/"results/val_qids_e2.json"))
    tokenizer=AutoTokenizer.from_pretrained(root/"models/mxbai-embed-large-v1",local_files_only=True)
    budgets={}
    for n,ix in sets.items():
        values=np.array([[len(tokenizer(PREFIX+rows[i][k],verbose=False)["input_ids"]) for k in ("raw_query","query")]
                         for i in ix])
        raw,clean=values.T
        budgets[n]=dict(raw_over_512=int(sum(raw>512)),clean_over_512=int(sum(clean>512)),
                        restored_by_cleaning=int(sum((raw>512)&(clean<=512))),mean_extra_tokens=float((raw-clean).mean()))
    save(manifest,dict(rows=listed,sha256=digest(listed),counts=summary,reference_ids=[r["qid"] for r in history_refs],
           ce_exposure=ce,input_budgets=budgets,
           source_sha256={f.parent.name:file_hash(f) for f in sorted((root/"data/track1_tempo").glob("*/examples_train.jsonl"))},
           fit_checkpoint_sha256=file_hash(base/"seed431/large-0-e8.pt"),input_sha256=digest(request),
           exact_similarity_threshold=.85,near_rule="NFKC casefold word normalization char_wb TF-IDF 3-5, full 1211 fit"))
    print(summary)


def encode_cpu(root, request, checkpoint, folder):
    import torch
    from transformers import AutoModel, AutoTokenizer
    from train_step_query_adapter import PREFIX, install_adapters, load_adapter

    began=perf_counter()
    torch.set_num_threads(4)
    model_path=root/"models/mxbai-embed-large-v1"
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    model=AutoModel.from_pretrained(model_path,local_files_only=True,
                                  torch_dtype=torch.float32,attn_implementation="sdpa").eval()
    paths=install_adapters(model)
    load_adapter(paths,torch.load(checkpoint,map_location="cpu",weights_only=True))
    model.eval()
    encoded=[tokenizer(PREFIX+r["query"],max_length=512,truncation=True) for r in request]
    ordered=sorted(range(len(request)),key=lambda i:len(encoded[i]["input_ids"]))
    vectors=np.empty((len(request),model.config.hidden_size),np.float32)
    tokens=padded=batches=0
    setup=perf_counter()-began
    began=perf_counter()
    with torch.inference_mode():
        for offset in range(0,len(ordered),4):
            ix=ordered[offset:offset+4]
            batch=tokenizer.pad([encoded[i] for i in ix],padding=True,return_tensors="pt")
            mask=batch.attention_mask.unsqueeze(-1)
            hidden=model(**batch).last_hidden_state.float()
            pooled=(hidden*mask).sum(1)/mask.sum(1)
            vectors[ix]=torch.nn.functional.normalize(pooled,dim=-1).numpy()
            tokens+=int(mask.sum());padded+=mask.numel();batches+=1
            if batches%16==0: print("CPU query encoding",offset+len(ix),"/",len(request),flush=True)
    seconds=perf_counter()-began
    folder.mkdir(exist_ok=True)
    np.save(folder/"vectors-adapted.npy",vectors)
    summary=dict(query_sha256=digest(request),checkpoint_sha256={"adapted":file_hash(checkpoint)},
                 device="CPU",query_dtype="float32",setup_seconds=setup,
                 query_profiles={"adapted":dict(model_inputs=len(request),forward_batches=batches,input_tokens=tokens,
                 padded_tokens=padded,seconds=seconds,api_calls=0,generated_tokens=0,gpu_mib=0)})
    (folder/"summary.json").write_text(json.dumps(summary),encoding="utf8")


def replay_sentinels(root,work,manifest,output,device):
    """Measure the numerical effect of encoding on this worker using known candidate IDs."""
    m=load(manifest)
    refs=m["reference_ids"]
    archived=load(root/"experiments/deep-nomination-20261201/two-probe.json.gz")
    original={r["qid"]:r for r in archived["rows"] if r["domain"]=="history" and r["qid"] in refs}
    assert len(original)==len(refs)
    vec=np.load(work/("encoder-raw-"+device)/"vectors-adapted.npy")[:len(refs)]
    with (root/"data/track1_tempo/history/documents.jsonl").open(encoding="utf8") as f:
        ids=[json.loads(line)["id"] for line in f]
    bank=np.load(root/"emb"/f"doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    heads=search(bank,vec)
    probes=[]
    for qid,q,head in zip(refs,vec,heads,strict=True):
        probes.extend(build_probes(dict(qid=qid,domain="history"),q.astype(float),bank[head[:5]].astype(float)))
    hits=search(bank,probes).reshape(len(refs),6,100)
    result=[]
    for qid,head,branches in zip(refs,heads,hits,strict=True):
        original_pools=original[qid]["pools"]
        base=[ids[i] for i in head]
        replay={"base":base}
        for name,pair in (("disagreement",(0,1)),("centroid",(2,3)),("random",(4,5)),("one_centroid",(2,))):
            replay[name]=list(dict.fromkeys([*base[:80],*(ids[i] for i in branches[list(pair)].T.flat)]))[:100]
        result.append(dict(qid=qid,overlap={k:len(set(pool)&set(original_pools[k])) for k,pool in replay.items()},
                           head_agreement=base[:5]==original_pools["base"][:5]))
    save(output,dict(manifest_sha256=m["sha256"],device=device,rows=result,
                     overlap_mean={k:np.mean([r["overlap"][k] for r in result]) for k in replay}))


def freeze(root,work,manifest,output,device):
    m=load(manifest)
    assert m["sha256"]==digest(m["rows"])
    request=load(work/"questions.private.json.gz")
    assert digest(request["rows"])==m["input_sha256"]
    base=root/"experiments/query-data-coverage-20261130"
    ck=base/"seed431/large-0-e8.pt"
    assert m["fit_checkpoint_sha256"]==file_hash(ck)
    enc=work/("encoder-raw-"+device)
    if not (enc/"summary.json").exists():
        if device=="cpu":
            encode_cpu(root,request["rows"],ck,enc)
        else:
            subprocess.run([sys.executable,str(Path(__file__).with_name("encode_fixed_query_adapters.py")),
                        "--inputs",str(work/"questions.private.json.gz"),"--output",str(enc),
                        "--model",str(root/"models/mxbai-embed-large-v1"),"--adapter","adapted="+str(ck),
                        "--gpu-fraction",".20"],check=True)
    profile=load(enc/"summary.json")
    assert profile["query_sha256"]==m["input_sha256"] and profile["checkpoint_sha256"]["adapted"]==m["fit_checkpoint_sha256"]
    vectors=np.load(enc/"vectors-adapted.npy")
    provenance=load(base/"seed431/summary.json")["queries"]
    ix={(r["domain"],r["qid"]):i for i,r in enumerate(provenance) if r["dataset"]=="reteco"}
    reference=np.load(base/"seed431/vectors-large_e8.npy")[[ix["history",q] for q in m["reference_ids"]]]
    n=len(reference)
    cos=np.sum(reference*vectors[:n],axis=1)/(np.linalg.norm(reference,axis=1)*np.linalg.norm(vectors[:n],axis=1))
    assert cos.min()>.9999 and [r["qid"] for r in request["rows"][n:]]==[r["qid"] for r in m["rows"]]
    qvectors=vectors[n:]
    docfile=root/"data/track1_tempo/history/documents.jsonl"
    with docfile.open(encoding="utf8") as f:
        ids=[json.loads(line)["id"] for line in f]
    matrix=root/"emb"/f"doc_emb_mxbai_{len(ids)}.npy"
    bank=np.load(matrix,mmap_mode="r")
    started=perf_counter()
    base_hits=search(bank,qvectors)
    base_s=perf_counter()-started
    preds=[]
    started=perf_counter()
    # Small query blocks bound memory on a shared machine.
    for start in range(0,len(qvectors),32):
        subset=m["rows"][start:start+32]
        branches=[]
        for j,r in enumerate(subset,start):
            branches.extend(build_probes(r,qvectors[j].astype(float),bank[base_hits[j,:5]].astype(float)))
        found=search(bank,branches).reshape(len(subset),6,100)
        for j,(r,ranks) in enumerate(zip(subset,found,strict=True),start):
            baseline=[ids[i] for i in base_hits[j]]
            pools=dict(base=baseline)
            for name,probes in (("disagreement",(0,1)),("centroid",(2,3)),("random",(4,5)),("one_centroid",(2,))):
                pools[name]=list(dict.fromkeys([*baseline[:80],*(ids[i] for i in ranks[list(probes)].T.flat)]))[:100]
                assert len(pools[name])==100 and pools[name][:80]==baseline[:80]
            preds.append(dict(domain="history",qid=r["qid"],size=328,pools=pools))
        print("locked block",start+len(subset),flush=True)
    scan_s=perf_counter()-started
    save(output,dict(rows=preds,sha256=digest(preds),manifest_sha256=m["sha256"],document_sha256=file_hash(docfile),
        vector_file_sha256=file_hash(matrix),encoder=profile,reference_vector_min_cosine=float(cos.min()),
        base_seconds=base_s,six_probe_seconds=scan_s,domain_size=len(ids),query_count=len(qvectors)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    cli.add_argument("stage",choices=("audit","freeze","verify"))
    for arg in ("root","work","manifest","output"):
        cli.add_argument("--"+arg,type=Path,required=arg!="output")
    args=cli.parse_args()
    with threadpool_limits(limits=3):
        if args.stage=="audit": audit(args.root,args.work,args.manifest)
        elif args.stage=="freeze": freeze(args.root,args.work,args.manifest,args.output,args.device)
        else: replay_sentinels(args.root,args.work,args.manifest,args.output,args.device)
