"""Audit document-ID relabeling in the released score-to-rank submission stages."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from audit_official_consensus_compute import archived, identity, load
from conditional_residual_retrieval import file_sha, save
from eval_evidence_reasoner import select_evidence_pool
from lib_reteco import read_trec_run
from predict_maintained_consensus import archived_dev, compute_reference, predict


def check(row, scores, model, expected):
    docs = row["docs"]
    head = compute_reference(docs[:30], scores, model)
    pool = select_evidence_pool(docs, head, (row["pointwise_8b"],row["yuanbao"]), 2)
    if head != row["reference"] or predict(row) != expected or set(pool)!=set(row["observations"]):
        raise ValueError(f"Archived baseline does not match for {identity(row)}")
    d,q = identity(row)
    mappings = [
        {x:f"opaque-{i:02d}" for i,x in enumerate(sorted(docs,reverse=True))},
        {x:sha256(f"{d}/{q}/{i}/audit".encode()).hexdigest()[:20] for i,x in enumerate(docs)},
    ]
    for symbols in mappings:
        if len(set(symbols.values())) != len(docs):
            raise ValueError("The relabeling is not bijective")
        renamed = [symbols[x] for x in docs]
        views = {view:{symbols[x]:v for x,v in bank.items()} for view,bank in scores.items()}
        letters = {name:{symbols[x]:v for x,v in row[name].items()}
                   for name in ("pointwise_8b","yuanbao","observations")}
        ref = compute_reference(renamed[:30],views,model)
        evidence = select_evidence_pool(renamed,ref,(letters["pointwise_8b"],letters["yuanbao"]),2)
        result = predict(letters | {"docs":renamed,"reference_inputs":{"docs":renamed[:30],"scores":views}},model)
        if (ref != [symbols[x] for x in head] or evidence != [symbols[x] for x in pool]
            or result != [symbols[x] for x in expected]):
            raise ValueError(f"Relabeling changed a submission stage for {d}/{q}")
    return len(mappings)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","runs","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    start,cpu=perf_counter(),process_time()
    archive=args.archive
    paths = [archive/f"rerank_headroom_{v}_scores_20261125.tar.gz" for v in ("temporal","dispersed")]
    views=defaultdict(dict)
    for path in paths:
        for packet in archived(path).values():
            for row in packet["per_query"]:
                views[identity(row)][packet["evidence_mode"]]=row["scores"]
    model_path=archive/"maintained_reference_model_20261203.json"
    model=load(model_path)
    rows=archived_dev(archive)
    run_paths={d:args.runs/f"{d}.trec" for d,_ in views}
    runs={d:read_trec_run(p) for d,p in run_paths.items()}
    totals=defaultdict(int)
    for row in rows:
        d,q=identity(row)
        expected=[doc for _,_,doc in runs[d][q]]
        totals[d]+=check(row,views[d,q],model,expected)
    sources=paths+[model_path,*run_paths.values(),*(archive/n for n in (
        "reasoner_candidate_official_scores_20261126.tar.gz","evidence_reasoner_official_scores_20261126.tar.gz",
        "evidence_document_repair_20261125.json"))]
    count=sum(totals.values())
    save(args.output,dict(queries=len(rows),relabelings=count,domain_relabelings=dict(totals),
                          checked_positions=dict(reference=10*count,evidence=14*count,final=10*count),
                          file_sha256={p.name:file_sha(p) for p in sources},
                          wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                          model_calls=0,prompt_tokens=0,gpu_seconds=0,api_cost=0))
    print(len(rows),"topics;",count,"exact relabelings across reference, evidence selection, and final rank")


if __name__=="__main__":
    main()
