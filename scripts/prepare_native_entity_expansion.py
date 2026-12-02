"""Prepare the fixed RETECO panels for the externally frozen phrase extractor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import strip_html,terms
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from score_specialist_shortlists import evidence
from test_deep_nominations import save


def prepare(root,work):
    base=root/"experiments/deep-nomination-20261201"
    source=load(base/"inputs.private.json.gz")["rows"]
    groups=defaultdict(list)
    for r in source:
        if r["size"] in (242,191):
            groups[r["domain"]].append(r)
    rows=[]
    for domain,group in sorted(groups.items()):
        folder=root/"data/track1_tempo"/domain
        wanted={r["qid"] for r in group}
        questions={}
        with (folder/"examples_train.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                if r["id"] in wanted:
                    questions[r["id"]]=r["query"]
        assert questions.keys()==wanted
        corpus=read_documents(folder/"documents.jsonl",{d for r in group for d in r["top100"][:3]})
        for r in group:
            raw=questions[r["qid"]]
            cleaned=" ".join(strip_html(raw).split())
            excerpts=[" ".join(evidence(corpus[d],terms(cleaned),"dispersed").split()[:160])
                      for d in r["top100"][:3]]
            rows.append(dict(qid=domain+"::"+r["qid"],native_qid=r["qid"],domain=domain,
                             cohort=str(r["size"]),dataset=domain,query=cleaned,retrieval_query=raw,
                             excerpts=excerpts,placebo=[],base=r["top100"]))
        print("prepared",domain,len(group),flush=True)
    assert len(rows)==433 and len({r["qid"] for r in rows})==433
    work.mkdir(exist_ok=True)
    save(work/"inputs.private.json.gz",dict(rows=rows,sha256=digest(rows)))
    print("native inputs frozen",digest(rows),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--work",type=Path,required=True)
    a=cli.parse_args()
    prepare(a.root,a.work)
