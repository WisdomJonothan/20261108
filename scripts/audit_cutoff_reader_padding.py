"""Measure padding on the frozen cutoff prompts without invoking a model."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from benchmark_pairwise_replacement_v2 import terms
from build_maintained_shortlists import read_text
from conditional_residual_retrieval import file_sha, load, save
from run_qwen3_rerank import PREFIX, SUFFIX
from score_cutoff_provenance_reader import SHORT_CONTEXT, TOKENIZER_SHA
from score_specialist_shortlists import TEMPORAL_INSTRUCT, evidence


def chunks(values, size):
    return [values[i:i+size] for i in range(0,len(values),size)]


def physical_order(lengths, batch):
    groups = []
    for values in chunks(lengths,batch):
        short = [n for n in values if n <= SHORT_CONTEXT]
        if short:
            groups.append(short)
        groups.extend([n] for n in values if n > SHORT_CONTEXT)
    return groups


def length_order(lengths, batch):
    short = sorted(n for n in lengths if n <= SHORT_CONTEXT)
    return chunks(short,batch) + [[n] for n in lengths if n > SHORT_CONTEXT]


def summarize(batches):
    return dict(batches=len(batches), input_tokens=sum(map(sum,batches)),
                padded_tokens=sum(len(x)*max(x) for x in batches),
                padded_square_positions=sum(len(x)*max(x)**2 for x in batches),
                max_padded_tokens=max(len(x)*max(x) for x in batches))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","lock","tokenizer","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--batch",type=int,default=24)
    args=cli.parse_args()
    if args.output.exists() or args.batch < 1:
        cli.error("Use a fresh output and positive batch size")
    start=perf_counter()
    lock,fixture=load(args.lock),load(args.fixture)
    if file_sha(args.fixture)!=lock["fixture_sha256"] or file_sha(args.tokenizer)!=TOKENIZER_SHA:
        raise ValueError("Use the exact frozen fixture and reader tokenizer")
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    groups=defaultdict(list)
    for row in fixture["rows"]:
        groups[row["group"]].append(row)
    output={}
    for group,rows in groups.items():
        path=args.fixture.parent/"corpus"/group/"documents.jsonl"
        if file_sha(path)!=lock["corpus"][group]:
            raise ValueError(f"The requested excerpt corpus changed for {group}")
        corpus=read_text(path,{d for r in rows for d in r["docs"]})
        rendered=[]
        for row in rows:
            question=row["query"]
            vocab=terms(question)
            for doc in row["docs"]:
                text=evidence(corpus[doc],vocab,"dispersed")
                rendered.append(f"{PREFIX}<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {question}\n<Document>: {text}{SUFFIX}")
        lengths=[len(x.ids) for x in tokenizer.encode_batch(rendered,add_special_tokens=False)]
        current=physical_order(lengths,args.batch)
        reordered=length_order(lengths,args.batch)
        if sorted(n for part in current for n in part)!=sorted(n for part in reordered for n in part):
            raise ValueError("The two schedules must contain exactly the same inputs")
        output[group]=dict(queries=len(rows),inputs=len(lengths),max_prompt_tokens=max(lengths),
                           singleton_inputs=sum(n>SHORT_CONTEXT for n in lengths),
                           contiguous=summarize(current),length_order=summarize(reordered))
        print(group,len(lengths),flush=True)
    save(args.output,dict(groups=output,batch_size=args.batch,short_context=SHORT_CONTEXT,
                          lock_sha256=file_sha(args.lock),tokenizer_sha256=TOKENIZER_SHA,
                          seconds=perf_counter()-start,model_calls=0,gpu_seconds=0))


if __name__=="__main__":
    main()
