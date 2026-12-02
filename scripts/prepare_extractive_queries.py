"""Freeze source-checked entity expansions and a corpus-frequency matched heuristic."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from time import perf_counter

from confirm_reference_scale import load
from lib_reteco import load_corpus
from score_query_fusion_ce import digest
from test_deep_nominations import save


def words(text):
    return re.findall(r"\w+",text.casefold())


def normalize(text):
    return " ".join(words(text))


def filter_phrases(values,question,excerpts,verify):
    if not isinstance(values,list):
        return []
    original=set(words(question))
    sources=[" "+normalize(s)+" " for s in excerpts]
    selected=[]
    seen=set()
    for value in values:
        if not isinstance(value,str) or not 1<=len(value.split())<=8:
            continue
        norm=normalize(value)
        if not norm or norm in seen:
            continue
        if verify and (not any(" "+norm+" " in source for source in sources) or set(words(value))<=original):
            continue
        seen.add(norm)
        selected.append(value)
        if len(selected)==3:
            break
    return selected


def prepare(root,work,own_only=False):
    start=perf_counter()
    raw=load(work/"inputs.private.json.gz")
    gen=load(work/"extractions.private.json.gz")
    assert digest(raw["rows"])==raw["sha256"]==gen["input_sha256"]
    expected=len(raw["rows"])*(1 if own_only else 2)
    assert gen["extractive"] and digest(gen["rows"])==gen["sha256"] and len(gen["rows"])==expected
    generated={(r["qid"],r["arm"]):r for r in gen["rows"]}
    assert len(generated)==expected
    df_start=perf_counter()
    _,documents=load_corpus(root/"experiments/query-data-coverage-20261130/confirmation/musique/data/track1_tempo/musique")
    df=Counter(t for text in documents for t in set(words(text)))
    df_seconds=perf_counter()-df_start
    heuristic_seconds=0.
    idf=lambda t:math.log((len(documents)+1)/(df[t]+1))
    stats,results=Counter(),[]
    pattern=re.compile(r"\b[A-Z][a-zA-Z'-]*(?:\s+[A-Z][a-zA-Z'-]*)+\b")
    for r in raw["rows"]:
        variants=(("evidence",r["excerpts"]),) if own_only else (("evidence",r["excerpts"]),("placebo",r["placebo"]))
        for arm,excerpts in variants:
            g=generated[r["qid"],arm]
            try:
                parsed=json.loads(g["followup"])
            except json.JSONDecodeError:
                parsed=None
            stats[arm+"/invalid_json"]+=int(not isinstance(parsed,list))
            for verify in (True,False):
                selected=filter_phrases(parsed,r["query"],excerpts,verify)
                name=arm if verify else arm+"_unverified"
                stats[name+"/empty"]+=int(not selected)
                stats[name+"/phrases"]+=len(selected)
                results.append(dict(g,arm=name,followup=" | ".join(selected),phrases=selected,
                                    cost_origin=r["qid"]+"/"+arm))
        tick=perf_counter()
        phrases=list(dict.fromkeys(m.group() for s in r["excerpts"] for m in pattern.finditer(s)))
        original=set(words(r["query"]))
        phrases.sort(key=lambda value:-sum(idf(t) for t in words(value) if t not in original))
        selected=filter_phrases(phrases,r["query"],r["excerpts"],True)
        elapsed=perf_counter()-tick
        heuristic_seconds+=elapsed
        results.append(dict(qid=r["qid"],domain=r["domain"],cohort=r["cohort"],arm="heuristic",
                            followup=" | ".join(selected),phrases=selected,prompt_tokens=0,
                            generated_tokens=0,seconds=0.,peak_allocated_mib=0.,peak_reserved_mib=0.,
                            model_calls=0,cpu_seconds=elapsed,cost_origin="cpu"))
    output=work/"extractive-retrieval"
    output.mkdir(exist_ok=True)
    save(output/"inputs.private.json.gz",raw)
    if (work/"original-pools.json.gz").exists():
        save(output/"original-pools.json.gz",load(work/"original-pools.json.gz"))
    save(output/"generations.private.json.gz",dict(rows=results,sha256=digest(results),
             input_sha256=raw["sha256"],source_generation_sha256=gen["sha256"],
             gpu=gen["gpu"],model=gen["model"],stats=stats,
             preparation=dict(df_seconds=df_seconds,heuristic_seconds=heuristic_seconds,
                              total_cpu_stage_seconds=perf_counter()-start),
             cost_note="verified/unverified arms reuse a single generation; heuristic CPU preparation excluded from zero neural time"))
    print(dict(stats))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--own-only",action="store_true")
    a=cli.parse_args()
    prepare(a.root,a.work,a.own_only)
