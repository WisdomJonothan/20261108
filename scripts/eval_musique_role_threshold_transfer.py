"""Transfer RETECO pilot calibration to locked natural MuSiQue role reversals."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from check_head_release import fingerprint
from conditional_residual_retrieval import file_sha, load, save
from eval_grounded_role_claims import GENERIC, SUPPORT
from eval_grounded_role_thresholds import interval
from eval_temporal_query_contrast import score_qwen_variants
from score_query_fusion_ce import digest


def measure(args):
    start = perf_counter()
    from run_qwen3_rerank import INSTRUCT

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    fixture = load(args.work/"scoring-inputs.private.json.gz")
    docs_path = args.work/"data/musique/documents.jsonl"
    if (fixture["input_sha256"] != lock["input_sha256"] or digest(fixture["rows"]) != lock["input_sha256"]
            or file_sha(docs_path) != lock["scoring_corpus_sha256"]):
        raise ValueError("The established MuSiQue scoring inputs changed")
    docs = {r["id"]:r["content"] for r in map(json.loads,docs_path.read_text(encoding="utf-8").splitlines())}
    keys = [(r["qid"],d) for r in fixture["rows"] for d in r["docs"]]
    pairs = [(r["query"],docs[d]) for r in fixture["rows"] for d in r["docs"]]
    if len(set(keys)) != len(keys) or len(keys) != lock["distinct_scored_query_documents"]:
        raise ValueError("Unexpected MuSiQue query-document workload")
    arms = dict(topical=INSTRUCT,explicit_support=SUPPORT,generic_support=GENERIC)
    profiles = {}
    results = score_qwen_variants(args.model,dict.fromkeys(arms,pairs),arms,3,
                                   device="cuda",precision="bfloat16",profiles=profiles)
    records = [dict(qid=q,docid=d,logits={a:results[a][0][i] for a in arms})
               for i,(q,d) in enumerate(keys)]
    save(args.output,dict(rows=records,rows_sha256=digest(records),profiles=profiles,
                         model_sha256=file_sha(args.model/"model.safetensors"),lock_sha256=file_sha(args.lock),
                         wall_seconds=perf_counter()-start,paid_api_calls=0))


def credit(score):
    return float(score>0) + .5*float(score==0)


def compare(a,b,c,d,threshold):
    return dict(both_prefer=int(a>b and c>d),row_preference=(credit(a-b)+credit(c-d))/2,
                both_approve_correct_only=int(a>threshold and b<=threshold and c>threshold and d<=threshold),
                supported_accepted=(int(a>threshold)+int(c>threshold))/2,
                distractor_accepted=(int(b>threshold)+int(d>threshold))/2,
                balanced_accuracy=(int(a>threshold)+int(c>threshold)+int(b<=threshold)+int(d<=threshold))/4)


def grade(args):
    scoped = json.loads(args.lock.read_text(encoding="utf-8"))
    measured, calibrated = map(load,(args.measured,args.thresholds))
    if (measured["lock_sha256"] != file_sha(args.lock) or digest(measured["rows"]) != measured["rows_sha256"]
            or measured["model_sha256"] != calibrated["model_sha256"]
            or digest(scoped["cases"]) != scoped["cases_sha256"]
            or file_sha(args.source) != scoped["source_file_sha256"]):
        raise ValueError("A frozen score, threshold or released label source changed")
    bank = {(r["qid"],r["docid"]):r["logits"] for r in measured["rows"]}
    if len(bank) != scoped["distinct_scored_query_documents"]:
        raise ValueError("Missing or duplicate MuSiQue observations")
    expected_queries = {q for first,second,_,_ in scoped["cases"] for q in (first,second)}
    labels = {}
    for r in map(json.loads,args.source.read_text(encoding="utf-8").splitlines()):
        if r["id"] in expected_queries:
            labels[r["id"]] = {"wiki-"+fingerprint([p["title"],p["paragraph_text"]])[:24]: p["is_supporting"]
                               for p in r["paragraphs"]}
    cases = []
    for q,t,d,e in scoped["cases"]:
        if ([labels[q][d],labels[q][e],labels[t][e],labels[t][d]] != [True,False,True,False]):
            raise ValueError("A source passage's original MuSiQue support role changed")
        observed = {}
        for a,cal in calibrated["calibration"].items():
            scores = bank[q,d][a],bank[q,e][a],bank[t,e][a],bank[t,d][a]
            observed[a] = dict(default=compare(*scores,0.),retained_threshold=compare(*scores,cal["threshold"]))
        cases.append(dict(q=q,other=t,support_for_q=d,support_for_other=e,metrics=observed))
    by_pair = defaultdict(list)
    for r in cases:
        by_pair[r["q"],r["other"]].append(r)
    if len(by_pair) != 115 or len(cases) != 116:
        raise ValueError("Expected all tested MuSiQue role reversals")
    parent = {k:k for k in by_pair}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen = {}
    for pair,group in by_pair.items():
        nodes = {("q",q) for q in pair}
        nodes.update(("d",row[field]) for row in group for field in ("support_for_q","support_for_other"))
        for node in nodes:
            if node in seen:
                parent[find(pair)] = find(seen[node])
            else:
                seen[node] = pair
    result = {
        a:{setting:{metric:mean(mean(r["metrics"][a][setting][metric] for r in group)
                                for group in by_pair.values())
                    for metric in values}
           for setting,values in arms.items()}
        for a,arms in cases[0]["metrics"].items()
    }
    components = defaultdict(list)
    for pair,group in by_pair.items():
        components[find(pair)].append(group)
    sizes = sorted(map(len,components.values()),reverse=True)
    if len(sizes) != 21 or sizes[0]+sizes[1] != 70:
        raise ValueError("The established query-or-document overlap structure changed")
    bounds = {
        arm:interval({
            root:[mean(r["metrics"][arm]["retained_threshold"]["balanced_accuracy"]
                       -r["metrics"][arm]["default"]["balanced_accuracy"] for r in group)
                  for group in groups]
            for root,groups in components.items()})
        for arm in result
    }
    save(args.output,dict(question_pairs=len(by_pair),cases=cases,metrics=result,
                          measured_sha256=file_sha(args.measured),thresholds_sha256=file_sha(args.thresholds),
                          component_sizes=sizes, paired_balanced_accuracy_intervals=bounds))
    print(result,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage",required=True)
    for name, fields in (("measure",("lock","work","model")),("grade",("lock","source","measured","thresholds"))):
        sub = stages.add_parser(name)
        for field in (*fields,"output"):
            sub.add_argument("--"+field,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    {"measure":measure,"grade":grade}[args.stage](args)
