"""Use annotated antecedents only to diagnose already frozen follow-up outputs."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import re

from confirm_reference_scale import load
from score_query_fusion_ce import digest
from test_deep_nominations import save


def normalize(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def audit(root,work,out):
    inputs=load(work/"inputs.private.json.gz")
    gen=load(work/"generations.private.json.gz")
    assert digest(inputs["rows"])==inputs["sha256"]==gen["input_sha256"]
    assert digest(gen["rows"])==gen["sha256"] and len(gen["rows"])==945
    source={r["qid"]:r for r in inputs["rows"]}
    predictions={(r["qid"],r["arm"]):r for r in gen["rows"]}
    result=[]
    with (root/"data/external_evidence_20261129/musique-dev.jsonl").open(encoding="utf-8") as f:
        for line in f:
            raw=json.loads(line)
            q=raw["id"]
            if q not in source:
                continue
            r=source[q]
            steps=raw["question_decomposition"]
            parents={int(n) for step in steps for n in re.findall(r"#(\d+)",step["question"])}
            sinks=[step for i,step in enumerate(steps,1) if i not in parents]
            assert len(sinks)==1
            refs={int(n) for n in re.findall(r"#(\d+)",sinks[0]["question"])}
            answers=[normalize(steps[i-1]["answer"]) for i in refs]
            assert answers and all(answers)
            def all_found(text):
                text=" "+normalize(text)+" "
                return int(all(" "+a+" " in text for a in answers))
            flags=dict(original=all_found(r["query"]),visible=all_found(" ".join(r["excerpts"])))
            for arm in ("query_only","evidence","placebo"):
                flags[arm]=all_found(predictions[q,arm]["followup"])
                flags[arm+"_if_visible"]=flags[arm]*flags["visible"]
            result.append(dict(qid=q,domain=r["domain"],cohort=r["cohort"],flags=flags))
    assert len(result)==315
    counts=defaultdict(Counter)
    for r in result:
        counts[r["cohort"]]["n"]+=1
        counts[r["cohort"]].update(r["flags"])
    save(out,dict(rows=result,sha256=digest(result),counts=counts,generation_sha256=gen["sha256"],
                  diagnostic="Exact normalized strings only. Gold antecedents are used here after all generations froze."))
    print(dict(counts))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","output"):
        cli.add_argument("--"+k,type=Path,required=True)
    a=cli.parse_args()
    audit(a.root,a.work,a.output)
