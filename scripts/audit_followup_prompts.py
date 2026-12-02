"""Reconstruct generation prompts and verify their provenance without judgments."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from transformers import AutoTokenizer
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from test_deep_nominations import save


def audit(root,work,out,extractive=False,own_only=False):
    inputs=load(work/"inputs.private.json.gz")
    saved=load(work/("extractions.private.json.gz" if extractive else "generations.private.json.gz"))
    assert digest(inputs["rows"])==inputs["sha256"]==saved["input_sha256"]
    assert digest(saved["rows"])==saved["sha256"]
    tok=AutoTokenizer.from_pretrained(root/"models/qwen",local_files_only=True)
    lookup={}
    counters=defaultdict(Counter)
    for r in inputs["rows"]:
        if "donor" in r:
            assert r["qid"]!=r["donor"]
        variants=(("evidence",r["excerpts"]),("placebo",r["placebo"]))
        if own_only:
            variants=variants[:1]
        elif not extractive:
            variants=(("query_only",[]),*variants)
        for arm,excerpts in variants:
            assert all(len(s.split())<=160 for s in excerpts)
            prompt="Question:\n"+r["query"]+"\nRetrieved excerpts:\n"+"\n\n".join(excerpts)
            if extractive:
                prompt+="\nCopy at most three short entity names or phrases from the excerpts that could connect this question to further supporting evidence. Prefer specific connecting information absent from the question. Each phrase must be copied exactly from an excerpt and have at most eight words. Output only a JSON array of strings. If none is useful, output []."
            else:
                prompt+="\nWrite one short search query to find the missing connection needed to answer the question. Use specific entities supported by the excerpts when available. Output only the search query."
            text=tok.apply_chat_template([dict(role="system",content="You write concise retrieval queries."),
                                         dict(role="user",content=prompt)],tokenize=False,add_generation_prompt=True)
            ids=tok(text)["input_ids"]
            lookup[r["qid"],arm]=(digest(text),min(len(ids),2048))
            counters[arm]["planned"]+=1
            counters[arm]["over_cap"]+=int(len(ids)>2048)
            counters[arm]["raw_tokens"]+=len(ids)
    seen=set()
    for r in saved["rows"]:
        key=r["qid"],r["arm"]
        assert key not in seen
        seen.add(key)
        sha,n=lookup[key]
        assert r["prompt_sha256"]==sha and r["prompt_tokens"]==n
        counters[r["arm"]]["completed"]+=1
        counters[r["arm"]]["empty"]+=int(not r["followup"])
        counters[r["arm"]]["generation_cap"]+=int(r["generated_tokens"]==(96 if extractive else 72))
    with (root/"models/qwen/model.safetensors").open("rb") as f:
        model_sha=hashlib.file_digest(f,"sha256").hexdigest()
    save(out,dict(input_sha256=inputs["sha256"],generation_sha256=saved["sha256"],
                  counters=counters,completed=len(seen),complete=len(seen)==len(lookup),
                  model_sha256=model_sha))
    print(len(seen),"/",len(lookup),dict(counters),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractive",action="store_true")
    parser.add_argument("--own-only",action="store_true")
    for k in ("root","work","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    audit(a.root,a.work,a.output,a.extractive,a.own_only)
