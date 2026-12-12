"""Finish the frozen reader with checkpointed, length-aware GPU batches."""

import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from score_cutoff_provenance_reader import MODEL_SHA, SHORT_CONTEXT, TOKENIZER_SHA, read_text
from score_query_fusion_ce import digest


def atomic_save(path, value):
    temp = path.with_suffix(".partial.json.gz")
    save(temp, value)
    temp.replace(path)


def batches(lengths, cap, budget):
    current = []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        n = lengths[i]
        if current and (len(current) == cap or (len(current)+1)*n > budget or n > SHORT_CONTEXT):
            yield current
            current = []
        if n > SHORT_CONTEXT:
            yield [i]
        else:
            current.append(i)
    if current:
        yield current


def check_existing(record, identity, rows):
    common = ("lock","model","tokenizer","instruction","dtype")
    if (any(record["identity"].get(k) != identity[k] for k in common)
        or digest(record["rows"]) != record["rows_sha256"]
        or [(r["dataset"],*key(r),list(r["logits"])) for r in record["rows"]]
        != [(r["dataset"],*key(r),r["docs"]) for r in rows]):
        raise ValueError("An existing completed domain belongs to another experiment")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("lock","fixture","model","checkpoint","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--batch",type=int,default=24)
    cli.add_argument("--max-padded-tokens",type=int,default=6144)
    cli.add_argument("--resume-code-sha",help="A prior version with the same token batches and scoring")
    args = cli.parse_args()
    if args.output.exists() or args.batch < 1 or args.max_padded_tokens < SHORT_CONTEXT:
        cli.error("Use a fresh output and a valid batch budget")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
    from benchmark_pairwise_replacement_v2 import terms
    from run_qwen3_rerank import PREFIX, SUFFIX
    from score_specialist_shortlists import TEMPORAL_INSTRUCT, evidence

    start = perf_counter()
    lock, fixture = load(args.lock), load(args.fixture)
    if (file_sha(args.fixture) != lock["fixture_sha256"] or digest(lock["datasets"]) != lock["rows_sha256"]
        or file_sha(args.model/"model.safetensors") != MODEL_SHA or file_sha(args.model/"tokenizer.json") != TOKENIZER_SHA):
        raise ValueError("Frozen roster, fixture, or pinned model mismatch")
    eligible = {(dataset,*key(r)):r["documents"] for dataset,rows in lock["datasets"].items() for r in rows}
    if len(eligible) != len(fixture["rows"]) or any(
        eligible[r["dataset"],*key(r)] != r["docs"] for r in fixture["rows"]
    ):
        raise ValueError("The reader fixture changed")
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).to("cuda").eval()
    yes,no = [tokenizer.encode(v,add_special_tokens=False) for v in ("yes","no")]
    if len(yes)!=1 or len(no)!=1 or yes==no:
        raise ValueError("Expected single-token answers")
    identity = dict(lock=file_sha(args.lock),model=MODEL_SHA,tokenizer=TOKENIZER_SHA,code=file_sha(Path(__file__)),
                    batch=args.batch,max_padded_tokens=args.max_padded_tokens,torch=str(torch.__version__),
                    transformers=__version__,hardware=torch.cuda.get_device_name(),dtype="bfloat16",
                    instruction=TEMPORAL_INSTRUCT,schedule="length_bucket")
    compatible = identity | {"code":args.resume_code_sha} if args.resume_code_sha else identity
    groups=defaultdict(list)
    for r in fixture["rows"]:
        groups[r["group"]].append(r)
    fragments = args.checkpoint/"length-batches"
    fragments.mkdir(parents=True,exist_ok=True)
    records = {}
    for group,rows in sorted(groups.items(),key=lambda p:p[0]=="bright-robotics"):
        path = args.checkpoint/f"{group}.json.gz"
        if path.exists():
            record=load(path)
            check_existing(record,identity,rows)
        else:
            corpus_path = args.fixture.parent/"corpus"/group/"documents.jsonl"
            if file_sha(corpus_path)!=lock["corpus"][group]:
                raise ValueError("Staged evidence changed")
            corpus=read_text(corpus_path,{d for r in rows for d in r["docs"]})
            prompts=[]
            for r in rows:
                q=r["query"]
                vocab=terms(q)
                for d in r["docs"]:
                    passage=evidence(corpus[d],vocab,"dispersed")
                    prompts.append(f"{PREFIX}<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {q}\n<Document>: {passage}{SUFFIX}")
            ids=tokenizer(prompts,add_special_tokens=False,padding=False)["input_ids"]
            lengths=list(map(len,ids))
            if max(lengths)>model.config.max_position_embeddings:
                raise ValueError("An input exceeds the native context limit")
            all_values=[None]*len(ids)
            costs=[]
            plan=list(batches(lengths,args.batch,args.max_padded_tokens))
            torch.cuda.empty_cache()
            with torch.inference_mode():
                for number,indices in enumerate(plan):
                    partial=fragments/f"{group}-{number:05d}.json.gz"
                    tokens = [ids[i] for i in indices]
                    fingerprint=digest([identity,group,indices,tokens])
                    if partial.exists():
                        batch=load(partial)
                        old_fingerprint=digest([compatible,group,indices,tokens])
                        if batch["fingerprint"] not in (fingerprint,old_fingerprint):
                            raise ValueError("A batch checkpoint belongs to a different schedule")
                    else:
                        tick=perf_counter()
                        if torch.cuda.memory_reserved() > 4*1024**3:
                            torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                        inputs=tokenizer.pad({"input_ids":tokens},return_tensors="pt").to("cuda")
                        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                        values=(logits[:,yes[0]]-logits[:,no[0]]).cpu().tolist()
                        batch=dict(fingerprint=fingerprint,values=values,seconds=perf_counter()-tick,
                                   peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                   reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                        atomic_save(partial,batch)
                        del inputs,logits
                    for i,v in zip(indices,batch["values"],strict=True):
                        if not isfinite(v) or all_values[i] is not None:
                            raise ValueError("Invalid resumed logit")
                        all_values[i]=v
                    costs.append(batch)
                    if (number+1)%10==0:
                        print(group,number+1,"/",len(plan),"batches",flush=True)
            scored=[]
            offset=0
            for r in rows:
                end=offset+len(r["docs"])
                scored.append({k:r[k] for k in ("dataset","domain","qid")} |
                              dict(logits=dict(zip(r["docs"],all_values[offset:end],strict=True)),
                                   tokens=dict(zip(r["docs"],lengths[offset:end],strict=True))))
                offset=end
            record=dict(rows=scored,rows_sha256=digest(scored),identity=identity,cost=dict(
                group=group,dataset=rows[0]["dataset"],queries=len(rows),calls=len(ids),tokens=sum(lengths),
                max_tokens=max(lengths),batches=len(costs),long_singletons=sum(n>SHORT_CONTEXT for n in lengths),
                schedule=identity["schedule"],seconds=sum(c["seconds"] for c in costs),
                peak_mib=max(c["peak_mib"] for c in costs),reserved_mib=max(c["reserved_mib"] for c in costs)))
            atomic_save(path,record)
        records[group]=record
        print(group,sum(len(r["rows"]) for r in records.values()),"/",len(fixture["rows"]),flush=True)
    measured = [r for group in groups for r in records[group]["rows"]]
    atomic_save(args.output,dict(rows=measured,rows_sha256=digest(measured),identity=identity,
                                costs=[records[group]["cost"] for group in groups],
                                wall_seconds=perf_counter()-start,
                                prior_scorer_codes=sorted({r["identity"]["code"] for r in records.values()}),
                                resumed_batch_code=args.resume_code_sha,
                                paid_api_calls=0))


if __name__=="__main__":
    main()
