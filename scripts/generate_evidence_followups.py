"""Build and generate label-free follow-ups using frozen first-round retrieval."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

from benchmark_pairwise_replacement_v2 import terms
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence
from test_deep_nominations import save


def prepare(root,work):
    repo=Path(__file__).resolve().parents[1]
    p=load(repo/"results/analysis/two_probe_external_pools_20261202.json.gz")
    assert digest(p["rows"])==p["sha256"]
    queries={}
    for path in (root/"experiments/ordinary-nomination-confirmation-20261201/musique/questions.private.json.gz",
                 root/"experiments/two-probe-external-20261202/queries.private.json.gz"):
        for r in load(path)["rows"]:
            queries[r["qid"]]=r["query"]
    source=root/"experiments/query-data-coverage-20261130/confirmation/musique/data/track1_tempo/musique/documents.jsonl"
    with source.open(encoding="utf-8") as f:
        corpus={r["id"]:r["content"] for line in f for r in [json.loads(line)]}
    groups=defaultdict(list)
    for r in p["rows"]:
        if r["dataset"]=="musique" and r["domain"] in ("2-hop","3-hop"):
            groups[r["cohort"],r["domain"]].append(r)
    rows=[]
    for key,group in sorted(groups.items()):
        group=sorted(group,key=lambda r:digest(r["qid"]))
        snippets={}
        for r in group:
            q=queries[r["qid"]]
            snippets[r["qid"]]=[" ".join(evidence(corpus[d],terms(q),"dispersed").split()[:160])
                                 for d in r["pools"]["base"][:3]]
        for i,r in enumerate(group):
            donor=group[(i+1)%len(group)]["qid"]
            rows.append(dict(qid=r["qid"],domain=r["domain"],cohort=r["cohort"],query=queries[r["qid"]],
                             donor=donor,excerpts=snippets[r["qid"]],placebo=snippets[donor]))
    assert len(rows)==315
    work.mkdir(exist_ok=True)
    save(work/"inputs.private.json.gz",dict(rows=rows,sha256=digest(rows)))


def generate(root,work,extractive=False,own_only=False):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    source=load(work/"inputs.private.json.gz")
    assert source["sha256"]==digest(source["rows"])
    model=root/"models/qwen"
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.7)
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,torch_dtype=torch.float16).to("cuda").eval()
    dest=work/("extractions.private.json.gz" if extractive else "generations.private.json.gz")
    records=[]
    if dest.exists():
        prev=load(dest)
        assert prev["input_sha256"]==source["sha256"] and prev["sha256"]==digest(prev["rows"])
        assert prev.get("extractive",False)==extractive
        records=prev["rows"]
    done={(r["qid"],r["arm"]) for r in records}
    for r in source["rows"]:
        arms=(("evidence",r["excerpts"]),("placebo",r["placebo"]))
        if own_only:
            arms=arms[:1]
        if not extractive:
            arms=(("query_only",[]),*arms)
        for arm,excerpts in arms:
            if (r["qid"],arm) in done:
                continue
            prompt="Question:\n"+r["query"]+"\nRetrieved excerpts:\n"+"\n\n".join(excerpts)
            if extractive:
                prompt+="\nCopy at most three short entity names or phrases from the excerpts that could connect this question to further supporting evidence. Prefer specific connecting information absent from the question. Each phrase must be copied exactly from an excerpt and have at most eight words. Output only a JSON array of strings. If none is useful, output []."
            else:
                prompt+="\nWrite one short search query to find the missing connection needed to answer the question. Use specific entities supported by the excerpts when available. Output only the search query."
            messages=[dict(role="system",content="You write concise retrieval queries."),dict(role="user",content=prompt)]
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=tok(text,return_tensors="pt",truncation=True,max_length=2048).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            start=perf_counter()
            with torch.inference_mode():
                seq=net.generate(**inputs,max_new_tokens=96 if extractive else 72,do_sample=False,pad_token_id=tok.eos_token_id)
            new=seq[0,inputs["input_ids"].shape[1]:]
            value=tok.decode(new,skip_special_tokens=True).strip()
            records.append(dict(qid=r["qid"],domain=r["domain"],cohort=r["cohort"],arm=arm,
                                followup=value,prompt_sha256=digest(text),prompt_tokens=inputs["input_ids"].numel(),
                                generated_tokens=len(new),seconds=perf_counter()-start,
                                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            save(dest,dict(rows=records,sha256=digest(records),input_sha256=source["sha256"],
                           gpu=torch.cuda.get_device_name(),model=str(model),extractive=extractive))
            if len(records)%15==0:
                print(len(records),"/",len(source["rows"])*(1 if own_only else 2 if extractive else 3),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","generate","extract"))
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--own-only",action="store_true")
    a=p.parse_args()
    if a.stage=="prepare":
        prepare(a.root,a.work)
    else:
        generate(a.root,a.work,a.stage=="extract",a.own_only)
