"""Measure paired evidence readings of the same cutoff slates."""
import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path
from time import perf_counter

from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import key
from resume_cutoff_provenance_reader import atomic_save, batches
from score_cutoff_provenance_reader import MODEL_SHA, TOKENIZER_SHA, read_text
from score_query_fusion_ce import digest


ARMS = ("same_source", "cross_source")
INSTRUCTION = (
    "The document contains a Target passage and a Comparison passage. Given the complete query, "
    "answer yes if the Target passage supplies better direct evidence than the Comparison passage. "
    "Check that any requested event, entity, version and time conditions match the evidence in each "
    "passage. Answer no if the Target passage is no better."
)
REFERENCE = "allocated_mixed_yuanbao"
EDITED_COUNTS = {"reteco": 264, "bright": 355}


def paired_documents(row):
    shared, novel = row["winners"]["yuanbao"]
    first, second = row["pairs"]
    x = next(d for d in first if d != shared)
    y = next(d for d in second if d != novel)
    return dict(same_source=[[shared,x],[x,shared],[novel,y],[y,novel]],
                cross_source=[[shared,novel],[x,y],[novel,shared],[y,x]])


def freeze(args):
    from transformers import AutoTokenizer
    from benchmark_pairwise_replacement_v2 import terms
    from run_qwen3_rerank import PREFIX, SUFFIX
    from score_specialist_shortlists import evidence

    start = perf_counter()
    lock, fixtures = load(args.lock), load(args.fixture)
    source = load(args.selection)
    cutoff = load(args.cutoff)
    if (file_sha(args.fixture) != lock["fixture_sha256"] or digest(lock["datasets"]) != lock["rows_sha256"]
        or source["panels_sha256"] != digest(source["panels"])
        or source["sources"][args.cutoff.name] != file_sha(args.cutoff)
        or file_sha(args.model/"tokenizer.json") != TOKENIZER_SHA):
        raise ValueError("The source roster, text or tokenizer changed")
    local = {(r["dataset"],*key(r)):r for r in fixtures["rows"]}
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    plan = defaultdict(list)
    for name, rows in source["panels"].items():
        original = cutoff["datasets"][name]
        if digest(original["rows"]) != original["rows_sha256"]:
            raise ValueError("The original decisions changed")
        prior = {key(r):r for r in original["rows"]}
        edited = [r for r in rows if r["edited"]]
        if len(edited) != EDITED_COUNTS[name]:
            raise ValueError("The set of edited queries changed")
        for row in edited:
            original = prior[key(row)]
            if row["edits"]["yuanbao_then_yuanbao"] != original["edits"][REFERENCE] or row["base"] != original["base"]:
                raise ValueError("The original edit failed to replay")
            t = local[name,*key(row)]
            if original["documents"] != t["docs"]:
                raise ValueError("The original documents do not match the reading fixture")
            plan[t["group"]].append((row,t,paired_documents(row)))
    public, private, stats = {}, {}, {}
    for group, members in plan.items():
        data = args.fixture.parent/"corpus"/group/"documents.jsonl"
        if file_sha(data) != lock["corpus"][group]:
            raise ValueError("The original evidence source changed")
        docs = read_text(data,{d for r,_,_ in members for part in r["pairs"] for d in part})
        pub, ids = [], []
        for row,t,layout in members:
            query = t["query"]
            vocab = terms(query)
            text = {d:evidence(docs[d],vocab,"dispersed") for p in row["pairs"] for d in p}
            prompts = [f"{PREFIX}<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>:"
                       f"\nTarget passage: {text[a]}\nComparison passage: {text[b]}{SUFFIX}"
                       for arm in ARMS for a,b in layout[arm]]
            token_rows = tokenizer(prompts,add_special_tokens=False,padding=False)["input_ids"]
            tokens = {name:token_rows[4*i:4*(i+1)] for i,name in enumerate(ARMS)}
            lengths = {name:list(map(len, prompts)) for name,prompts in tokens.items()}
            if any(set(d for d,_ in pairs) != set(text) or set(d for _,d in pairs) != set(text)
                   for pairs in layout.values()):
                raise ValueError("Each arm must read every document once in each position")
            pub.append(dict(dataset=t["dataset"],domain=row["domain"],qid=row["qid"],pairs=layout,
                            lengths=lengths, input_sha256=digest(tokens)))
            ids.append(tokens)
        public[group], private[group] = pub, ids
        tokens = [t for r in pub for values in r["lengths"].values() for t in values]
        stats[group] = dict(queries=len(pub), max_tokens=max(tokens), long_inputs=sum(n>4096 for n in tokens),
                            tokens={a:sum(sum(r["lengths"][a]) for r in pub) for a in ARMS})
    save(args.inputs,dict(groups=private))
    save(args.output,dict(groups=public, group_stats=stats, inputs_sha256=file_sha(args.inputs),
                          cutoff_sha256=file_sha(args.cutoff), selection_sha256=file_sha(args.selection),
                          roster_sha256=digest(public), instruction=INSTRUCTION, tokenizer=TOKENIZER_SHA,
                          elapsed=perf_counter()-start))
    print("queries",sum(len(g) for g in public.values()),"max",max(x["max_tokens"] for x in stats.values()),
          "long",sum(x["long_inputs"] for x in stats.values()),flush=True)


def measure(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    start = perf_counter()
    public = load(args.input_lock)
    inputs = load(args.inputs)["groups"]
    if (public["inputs_sha256"] != file_sha(args.inputs) or public["roster_sha256"] != digest(public["groups"])
        or file_sha(args.model/"model.safetensors") != MODEL_SHA or file_sha(args.model/"tokenizer.json") != TOKENIZER_SHA):
        raise ValueError("Hash mismatch in tokens or pinned reader")
    torch.set_num_threads(3)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).to("cuda").eval()
    yes,no = [tokenizer.encode(v,add_special_tokens=False) for v in ("yes","no")]
    if len(yes)!=1 or len(no)!=1 or yes==no:
        raise ValueError("Expected single-token responses")
    identity = dict(lock=file_sha(args.input_lock),code=file_sha(Path(__file__)),model=MODEL_SHA,
                    tokenizer=TOKENIZER_SHA,torch=str(torch.__version__),transformers=__version__,
                    dtype="bfloat16",gpu=torch.cuda.get_device_name(),cap=24,budget=6144)
    args.checkpoint.mkdir(parents=True,exist_ok=True)
    summaries, rows = [], []
    group_order = sorted(public["groups"],key=lambda g:(public["group_stats"][g]["long_inputs"]>0,g))
    for group in group_order:
        items = public["groups"][group]
        tokens = inputs[group]
        if any(digest(t) != p["input_sha256"] for t,p in zip(tokens,items,strict=True)):
            raise ValueError("The per-question prompt identity changed")
        replies = [dict(dataset=p["dataset"], domain=p["domain"], qid=p["qid"], scores={}) for p in items]
        for arm in ARMS:
            arm_tokens = [sequence for t in tokens for sequence in t[arm]]
            lens = list(map(len,arm_tokens))
            if max(lens)>model.config.max_position_embeddings:
                raise ValueError("An input exceeds the pinned model's context")
            values = [None]*len(lens)
            costs = []
            schedule = list(batches(lens,identity["cap"],identity["budget"]))
            torch.cuda.empty_cache()
            with torch.inference_mode():
                for batch_index, indices in enumerate(schedule):
                    torch.cuda.reset_peak_memory_stats()
                    checkpoint = args.checkpoint/f"{group}-{arm}-{batch_index:05d}.json.gz"
                    batch_tokens = [arm_tokens[i] for i in indices]
                    signature = digest([identity,group,arm,indices,batch_tokens])
                    if checkpoint.exists():
                        record = load(checkpoint)
                        if record["sha256"] != signature:
                            raise ValueError("A prior batch belongs to a different run")
                    else:
                        tick = perf_counter()
                        if torch.cuda.memory_reserved() > 4*1024**3:
                            torch.cuda.empty_cache()
                        batch = tokenizer.pad({"input_ids":batch_tokens},return_tensors="pt").to("cuda")
                        logits = model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
                        margins = (logits[:,yes[0]]-logits[:,no[0]]).cpu().tolist()
                        record = dict(sha256=signature, margins=margins, seconds=perf_counter()-tick,
                                      peak_mib=torch.cuda.max_memory_allocated()/2**20,
                                      reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                        atomic_save(checkpoint,record)
                        del batch, logits
                    for i,score in zip(indices,record["margins"],strict=True):
                        if not isfinite(score) or values[i] is not None:
                            raise ValueError("Invalid or duplicate score")
                        values[i] = score
                    costs.append(record)
                    if (batch_index+1)%20==0:
                        print(group,arm,batch_index+1,"/",len(schedule),"batches",flush=True)
            for i,(p,r) in enumerate(zip(items,replies,strict=True)):
                r["scores"][arm] = {doc:s for (doc,_),s in zip(p["pairs"][arm],values[4*i:4*i+4],strict=True)}
            summaries.append(dict(group=group,dataset=items[0]["dataset"],arm=arm,queries=len(items),
                                  calls=len(lens),tokens=sum(lens),batches=len(costs),
                                  peak_mib=max(r["peak_mib"] for r in costs),
                                  reserved_mib=max(r["reserved_mib"] for r in costs),
                                  seconds=sum(r["seconds"] for r in costs), max_tokens=max(lens),
                                  long_inputs=sum(n>4096 for n in lens)))
        rows.extend(replies)
        print(group,len(rows),"/",sum(EDITED_COUNTS.values()),flush=True)
    atomic_save(args.output,dict(rows=rows,rows_sha256=digest(rows),identity=identity, costs=summaries,
                                 wall_seconds=perf_counter()-start,generation_tokens=0,paid_api_calls=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage",required=True)
    for stage, paths in (("freeze",("fixture","lock","selection","cutoff")),("measure",("input-lock","checkpoint"))):
        sub = stages.add_parser(stage)
        for field in ("model","inputs","output",*paths):
            sub.add_argument("--"+field,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.stage=="freeze" and args.inputs.exists()):
        parser.error("Use fresh files for new outputs")
    (freeze if args.stage=="freeze" else measure)(args)


if __name__=="__main__":
    main()
