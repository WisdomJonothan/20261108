"""Recompute published native recall and final nDCG from the archived IDs."""
import argparse
from collections import defaultdict
import gzip
import json
from math import isclose, log2
from pathlib import Path
from statistics import mean


def verify(root, results):
    def read(name):
        with gzip.open(results/(name+".json.gz"),"rt",encoding="utf-8") as stream:
            return json.load(stream)

    gold = defaultdict(set)
    for p in (root/"data/track1_tempo").glob("*/qrels_train.txt"):
        for line in p.read_text(encoding="utf-8").splitlines():
            q, _, doc, grade = line.split()
            if int(grade)>0:
                gold[p.parent.name,q].add(doc)
    def evaluate(ids, relevant, recall):
        assert len(set(ids))==len(ids) and relevant
        if recall:
            assert len(ids)==100
            return len(set(ids)&relevant)/len(relevant)
        assert len(ids)==10
        return (sum(1/log2(i+2) for i,k in enumerate(ids) if k in relevant) /
                sum(1/log2(i+2) for i in range(min(10,len(relevant)))))
    checks = 0
    files = [
        ("two_probe_pools_20261201","two_probe_native_20261201","pools"),
        ("two_probe_replication_pools_20261202","two_probe_replication_20261202","pools"),
        ("two_probe_ranked_20261202","two_probe_rerank_20261202","ranks"),
        ("probe_score_transfer_predictions_20261202","probe_score_transfer_20261202","ranks"),
    ]
    for preds, stats, field in files:
        archive = read(preds)
        summary = read(stats)
        assert archive["sha256"]==summary["sha256"]
        groups = defaultdict(lambda:defaultdict(list))
        seen = set()
        for r in archive["rows"]:
            d,q,n = r["domain"],r["qid"],str(r["size"])
            seed, pool = str(r.get("seed","")), r.get("pool_name","")
            rowid = (d,q,n,seed,pool)
            assert rowid not in seen
            seen.add(rowid)
            for name, ids in r[field].items():
                metric = name+"/recall" if field=="pools" else (pool+"/"+name if pool else name)
                groups[n,seed,metric][d].append(evaluate(ids,gold[d,q],field=="pools"))
        for (n,seed,metric), by_domain in groups.items():
            exp = summary["panels"][n]
            if seed:
                exp = exp[seed]
            exp = exp[metric]
            assert sum(map(len,by_domain.values()))==int(n)
            observed = {d:mean(vals) for d,vals in by_domain.items()}
            assert set(observed)==set(exp["per_domain"])
            for d,v in observed.items():
                assert isclose(v,exp["per_domain"][d],abs_tol=1e-12)
            assert isclose(mean(observed.values()),exp["point"],abs_tol=1e-12)
            checks+=1
        print(preds,len(seen),"rows verified")
    print(checks,"domain-macro scores and their domain components reproduced")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--results",type=Path,default=Path(__file__).resolve().parents[1]/"results/analysis")
    options=cli.parse_args()
    verify(options.root,options.results)
