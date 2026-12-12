"""Measure separate support and conflict scores on the same head evidence."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from eval_head_pair_consistency import fixture_id, keys
from score_query_fusion_ce import digest


INSTRUCTIONS = {
    "support": (
        "Find passages that directly establish a fact required by the question. Evidence for one requested "
        "part is sufficient if that part's time, entity and version conditions are satisfied."
    ),
    "time_conflict": (
        "Find passages that place a requested fact or event at a time that conflicts with the question's "
        "explicit temporal constraint. A date for an unrelated event, or missing evidence, is not a conflict."
    ),
    "entity_conflict": (
        "Find passages that attribute a requested fact or event to an entity or version that conflicts with "
        "the question's explicit requirements. A different topic, or missing evidence, is not a conflict."
    ),
}


def documents(row):
    a,b,c=row["actions"]
    docs=row["base"][:3]
    if ([a["incumbent"],a["challenger"],b["challenger"]]!=docs or b["incumbent"]!=docs[0]
        or [c["incumbent"],c["challenger"]]!=docs[1:]
        or a["inc_text"]!=b["inc_text"] or a["ch_text"]!=c["inc_text"] or b["ch_text"]!=c["ch_text"]):
        raise ValueError("The three pair prompts did not reuse the same document text")
    return (a["inc_text"],a["ch_text"],b["ch_text"])


def infer(args, instructions=INSTRUCTIONS):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__
    from run_qwen3_rerank import PREFIX, SUFFIX

    begin=perf_counter()
    lock,fixture=load(args.lock),load(args.fixture)
    if (file_sha(args.fixture)!=lock["fixture_sha256"] or
        [fixture_id(r) for r in fixture["rows"]]!=lock["rows"] or len(lock["rows"])!=659):
        raise ValueError("The original 659 query and evidence inputs changed")
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.50)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side="left")
    weights={p.name:file_sha(p) for p in sorted(args.model.glob("*.safetensors"))}
    identity=dict(weights=weights,tokenizer=file_sha(args.model/"tokenizer.json"),
                  fixture=file_sha(args.fixture),script=file_sha(Path(__file__)),batch=args.batch,
                  torch=str(torch.__version__),transformers=__version__,hardware=torch.cuda.get_device_name())
    if instructions != INSTRUCTIONS:
        identity["instructions"] = instructions
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.float16).to("cuda").eval()
    yes,no=[tokenizer.encode(text,add_special_tokens=False) for text in ("yes","no")]
    if len(yes)!=1 or len(no)!=1 or yes==no:
        raise ValueError("Expected distinct one-token yes and no choices")
    torch.cuda.synchronize()
    groups=defaultdict(list)
    for r in fixture["rows"]:
        groups[r["panel"],r["domain"]].append(r)
    args.checkpoint.mkdir(exist_ok=True,parents=True)
    output,costs=[],[]
    for (panel,domain),rows in groups.items():
        path=args.checkpoint/f"{panel}-{domain}.json.gz"
        if path.exists():
            record=load(path)
            if record["identity"]!=identity or record["rows_sha256"]!=digest(record["rows"]):
                raise ValueError("A checkpoint has a different scoring configuration")
        else:
            snippets=[(r["query"],text) for r in rows for text in documents(r)]
            scores=[dict(panel=r["panel"],domain=r["domain"],qid=r["qid"],docs=r["base"][:3],
                         logits={}) for r in rows]
            by_arm={}
            for arm,instruction in instructions.items():
                torch.cuda.reset_peak_memory_stats()
                mark=perf_counter()
                values,total_tokens,max_tokens,batches=[],0,0,0
                with torch.inference_mode():
                    for i in range(0,len(snippets),args.batch):
                        batch=snippets[i:i+args.batch]
                        messages=[f"{PREFIX}<Instruct>: {instruction}\n<Query>: {q}\n<Document>: {d}{SUFFIX}"
                                  for q,d in batch]
                        encoded=tokenizer(messages,padding=True,add_special_tokens=False,return_tensors="pt")
                        lengths=encoded["attention_mask"].sum(1).tolist()
                        if max(lengths)>2048:
                            raise ValueError("Frozen verification prompts exceed the nontruncated token budget")
                        total_tokens+=sum(lengths)
                        max_tokens=max(max_tokens,max(lengths))
                        batches+=1
                        ans=model(**encoded.to("cuda"),use_cache=False,logits_to_keep=1).logits[:,-1].float()
                        values.extend((ans[:,yes[0]]-ans[:,no[0]]).cpu().tolist())
                torch.cuda.synchronize()
                for j,r in enumerate(scores):
                    r["logits"][arm]=values[j*3:j*3+3]
                by_arm[arm]=dict(calls=len(values),tokens=total_tokens,max_tokens=max_tokens,batches=batches,
                                 seconds=perf_counter()-mark,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                 peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            record=dict(rows=scores,rows_sha256=digest(scores),identity=identity,
                        cost=dict(panel=panel,domain=domain,queries=len(rows),by_arm=by_arm))
            save(path,record)
        costs.append(record["cost"])
        output.extend(record["rows"])
        print(panel,domain,len(output),"/",len(fixture["rows"]),flush=True)
    by_id={keys(r):r for r in output}
    restored=[by_id[keys(r)] for r in fixture["rows"]]
    if len(restored)!=len(by_id) or len(by_id)!=len(output):
        raise ValueError("Score bank contains duplicate or missing query records")
    save(args.output,dict(rows=restored,rows_sha256=digest(restored),tokenizer=identity["tokenizer"],
                          weights=weights,identity=identity,lock_sha256=file_sha(args.lock),
                          costs=costs,end_to_end_seconds=perf_counter()-begin,paid_api_calls=0))


def inference_args(description):
    p=argparse.ArgumentParser(description=description)
    for f in ("fixture","lock","model","checkpoint","output"):
        p.add_argument("--"+f,type=Path,required=True)
    p.add_argument("--batch",type=int,default=16)
    args=p.parse_args()
    if args.output.exists():
        p.error("Use a fresh score destination")
    return args


if __name__=="__main__":
    infer(inference_args(__doc__))
