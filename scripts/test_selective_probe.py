"""Freeze and assess a domain-held-out selector for protected retrieval feedback."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank, ndcg
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from test_two_probe_recall import build_probes, search


OUT = Path(__file__).resolve().parents[1] / "results/analysis"
ARMS = ("base", "one_centroid", "disagreement")
FEATURES = ("mean_cosine", "minimum_cosine", "sd_cosine", "smaller_cluster_fraction")
NATIVE = "two_probe_pools_20261201.json.gz"
HISTORY = "history_probe_candidates_20261202.json.gz"
EXTERNAL = "two_probe_external_pools_20261202.json.gz"
BP = "selective_probe_{}_20261202.json.gz"
PROFILES = "selective_probe_costs_20261202.json"
def sample_indices():
    rng = np.random.default_rng(431)
    return np.array([np.sort(rng.choice(100, 5, replace=False)) for _ in range(64)])


SAMPLES = sample_indices()
PAIRS = np.array(list(combinations(range(5), 2)))


def checked(path):
    packet = load(path)
    assert digest(packet["rows"]) == packet["sha256"], path
    return packet


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    temp.replace(path)


def metadata(r):
    return dict(dataset=r.get("dataset", "reteco"), domain=r["domain"], qid=r["qid"],
                panel=str(r["size"]) if "size" in r else r["cohort"])


def key(r):
    return r["dataset"], r["panel"], r["domain"], r["qid"]


def report_panel(r):
    name = r["dataset"]+"/"+r["panel"]
    if r["dataset"]=="musique":
        name += "/4-hop" if r["domain"]=="4-hop" else "/2-3-hop"
    return name


def canonical(r):
    return metadata(r) | dict(pools={arm:r["pools"][arm] for arm in ARMS})


def assessment(include_history):
    paths = [NATIVE, EXTERNAL] + ([HISTORY] if include_history else [])
    return [canonical(r) for p in paths for r in checked(OUT/p)["rows"]]


def gold(root, rows):
    """Only materialize judgments for requested (domain, qid) keys."""
    answer = {}
    wanted = defaultdict(set)
    by_ds = defaultdict(list)
    for r in rows:
        if r["dataset"] == "reteco":
            wanted[r["domain"]].add(r["qid"])
        else:
            by_ds[r["dataset"]].append(r)
    for d, selected in wanted.items():
        bank = defaultdict(set)
        with (root/"data/track1_tempo"/d/"qrels_train.txt").open(encoding="utf8") as stream:
            for line in stream:
                q, _, doc, rel = line.split()
                if q in selected and int(rel) > 0:
                    bank[q].add(doc)
        assert set(bank) == selected
        answer.update({("reteco",d,q):g for q,g in bank.items()})
    for ds, group in by_ds.items():
        bank = label_bank(group, None, root/"data/external_evidence_20261129", ds)
        answer.update({(ds,d,q):v for (d,q),v in bank.items()})
    return answer


def recall(r, labels):
    truth = labels[r["dataset"],r["domain"],r["qid"]]
    assert truth
    arms = r["pools"]
    assert all(len(set(pool)) == len(pool) == 100 and pool[:80] == arms["base"][:80]
               for pool in arms.values())
    return np.array([len(truth.intersection(arms[a]))/len(truth) for a in ARMS])


def record(r, value):
    q = r["qid"] if r["dataset"]=="reteco" else r["qid"]+"_single"
    return r["domain"], q, float(value)


def oracle(root):
    rows = assessment(False)
    truth = gold(root, rows)
    panels = defaultdict(lambda: defaultdict(list))
    winners = defaultdict(Counter)
    for r in rows:
        v = recall(r, truth)
        name = report_panel(r)
        for i, a in enumerate(ARMS):
            panels[name][a].append(record(r,v[i]))
            panels[name]["oracle_minus_"+a].append(record(r,max(v)-v[i]))
        panels[name]["oracle"].append(record(r,max(v)))
        winners[name]["+".join(a for a,s in zip(ARMS,v) if s==max(v))] += 1
    results = {p:{k:bootstrap(x) for k,x in values.items()} for p,values in panels.items()}
    write_json(OUT/"selective_probe_oracle_20261202.json",dict(panels=results,winners=winners))
    for p,v in results.items():
        print(p,{a:round(v[a]["point"],5) for a in (*ARMS,"oracle")},flush=True)


def geometry(vecs):
    vecs = vecs.astype(np.float64)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    gram = vecs @ vecs.T
    ix = np.vstack((np.arange(5), SAMPLES))
    local = gram[ix[:,:,None], ix[:,None,:]]
    off = local[:,PAIRS[:,0],PAIRS[:,1]]
    centers = PAIRS[off.argmin(axis=1)]
    left = local[np.arange(len(ix)),centers[:,0]]
    right = local[np.arange(len(ix)),centers[:,1]]
    # Distinct seeds represent their own clusters; on an exact cosine tie,
    # choose the earlier position in the original ranking, including random samples.
    earlier = (ix[np.arange(len(ix)),centers[:,0]] < ix[np.arange(len(ix)),centers[:,1]])
    nleft = ((left>right) | ((left==right) & earlier[:,None])).sum(axis=1)
    stats = np.column_stack((off.mean(1),off.min(1),off.std(1),np.minimum(nleft,5-nleft)/5))
    mu, sd = stats[1:].mean(0), stats[1:].std(0)
    z = np.divide(stats[0]-mu,sd,out=np.zeros_like(mu),where=sd>1e-12)
    return np.clip(z,-5,5).tolist()


def prepare(root):
    study = root/"experiments/query-data-coverage-20261130"
    archive = load(root/"experiments/deep-nomination-20261201/inputs.private.json.gz")["rows"]
    fit = [metadata(r)|dict(pools={"base":r["top100"]}) for r in archive if r["size"]==450]
    assert len(fit) == 450
    rows = fit + assessment(True)
    assert len({key(r) for r in rows}) == len(rows)
    ix = {(r["domain"],r["qid"]):i for i,r in enumerate(load(study/"merged-vectors/summary.json")["queries"])
          if r["dataset"]=="reteco"}
    vectors = np.load(study/"seed431/vectors-large_e8.npy",mmap_mode="r")
    groups = defaultdict(list)
    for r in rows:
        ds = r["dataset"]
        groups[ds,r["domain"] if ds=="reteco" else ds].append(r)
    profiles = {}
    for (ds,domain), group in sorted(groups.items()):
        start = perf_counter()
        folder = root if ds=="reteco" else study/"confirmation"/ds
        with (folder/"data/track1_tempo"/domain/"documents.jsonl").open(encoding="utf8") as f:
            ids = [json.loads(line)["id"] for line in f]
        lookup = {k:i for i,k in enumerate(ids)}
        corpus = np.load(folder/"emb"/f"doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
        fit_rows, probes = [], []
        feature_s = 0.
        for r in group:
            start_features = perf_counter()
            head = [lookup[d] for d in r["pools"]["base"]]
            docs = corpus[head]
            r["features"] = geometry(docs)
            feature_s += perf_counter()-start_features
            if r["panel"] == "450":
                q = vectors[ix[domain,r["qid"]]].astype(float)
                assert np.max(np.diff(docs.astype(float) @ q)) < 1e-4
                probes.extend(build_probes(r,q,docs[:5].astype(float))[:3])
                fit_rows.append(r)
        scan = perf_counter()
        if fit_rows:
            ranks = search(corpus,probes).reshape(len(fit_rows),3,100)
            for r,hits in zip(fit_rows,ranks,strict=True):
                for arm, branches in (("one_centroid",[2]),("disagreement",[0,1])):
                    additions = (ids[i] for i in hits[branches].T.flat)
                    r["pools"][arm] = list(dict.fromkeys([*r["pools"]["base"][:80],*additions]))[:100]
                    assert len(r["pools"][arm]) == 100
        profiles[ds+"/"+domain] = dict(n=len(group),training_questions=len(fit_rows),documents=len(ids),
              feature_seconds=feature_s, additional_training_search_seconds=perf_counter()-scan,
              total_seconds=perf_counter()-start)
        print(ds,domain,profiles[ds+"/"+domain],flush=True)
    train = [r for r in rows if r["panel"]=="450"]
    features = [{k:v for k,v in r.items() if k!="pools"} for r in rows]
    save(OUT/BP.format("training"),dict(rows=train,sha256=digest(train)))
    save(OUT/BP.format("features"),dict(rows=features,sha256=digest(features)))
    write_json(OUT/PROFILES,dict(groups=profiles,sample_sha256=digest(SAMPLES.tolist()),
                                cpu_threads=3,additional_neural_calls=0,additional_prompt_tokens=0))


def fit_model(group):
    counts = Counter(r["domain"] for r in group)
    w = np.array([len(group)/len(counts)/counts[r["domain"]] for r in group])
    x = np.array([r["features"] for r in group])
    mu = np.average(x,axis=0,weights=w)
    sd = np.sqrt(np.average((x-mu)**2,axis=0,weights=w))
    sd[sd<=1e-12] = 1.
    z = (x-mu)/sd
    y = np.array([r["reward"] for r in group])
    reward = np.average(y,axis=0,weights=w)
    beta = np.linalg.solve(z.T@(w[:,None]*z)+25*np.eye(x.shape[1]),
                           z.T@(w[:,None]*(y-reward)))
    return dict(n=len(group),counts=dict(counts),mean=mu.tolist(),sd=sd.tolist(),
                beta=beta.tolist(),intercept=reward.tolist(),
                constant=ARMS[int(np.argmax([0.,*reward]))])


def freeze(root):
    dest = OUT/BP.format("predictions")
    if dest.exists():
        raise FileExistsError(dest)
    training = checked(OUT/BP.format("training"))
    features = checked(OUT/BP.format("features"))
    fit = training["rows"]
    assert len(fit)==450 and {r["panel"] for r in fit}=={"450"}
    truth = gold(root,fit)
    for r in fit:
        v = recall(r,truth)
        r["reward"] = (v[1:]-v[0]).tolist()
    test = [r for r in features["rows"] if r["panel"]!="450"]
    models, blocks = {}, defaultdict(list)
    for r in test:
        excluded = r["domain"] if r["dataset"]=="reteco" else None
        name = excluded or "ALL"
        if name not in models:
            models[name] = fit_model([f for f in fit if f["domain"]!=excluded])
        m = models[name]
        z = (np.array(r["features"])-m["mean"])/m["sd"]
        pred = (z@np.array(m["beta"])+m["intercept"]).tolist()
        r.update(model=name,constant=m["constant"],selected=ARMS[int(np.argmax([0.,*pred]))],
                 predicted_reward=pred)
        blocks[r["dataset"],r["panel"],r["domain"]].append(r)
    for block in blocks.values():
        order = sorted(block,key=lambda r:hashlib.sha256(r["qid"].encode()).hexdigest())
        for i,r in enumerate(order):
            other = order[(i+1)%len(order)]
            r["shuffled"] = other["selected"]
            r["shuffled_source_qid"] = other["qid"]
        assert Counter(r["selected"] for r in block)==Counter(r["shuffled"] for r in block)
    assert len(test)==1144 and len({key(r) for r in test})==len(test)
    assert models["history"]["n"]+sum(r["domain"]=="history" for r in fit)==450
    save(dest,dict(rows=test,sha256=digest(test),models=models,model_sha256=digest(models),
                   training_sha256=training["sha256"],features_sha256=features["sha256"],
                   feature_names=FEATURES,arm_order=ARMS))
    print("frozen",len(test),digest(test),digest(models),flush=True)


def grade(root):
    dest = OUT/BP.format("evaluation")
    if dest.exists():
        raise FileExistsError(dest)
    pred = checked(OUT/BP.format("predictions"))
    assert pred["model_sha256"]==digest(pred["models"])
    rows = assessment(True)
    history = {r["qid"]:r["pools"] for r in checked(OUT/HISTORY)["rows"]}
    lookup = {key(r):r for r in pred["rows"]}
    assert set(lookup)=={key(r) for r in rows}
    truth = gold(root,rows)
    results = defaultdict(lambda: defaultdict(list))
    choices = defaultdict(lambda: defaultdict(Counter))
    raw = []
    for r in rows:
        name = report_panel(r)
        pr = lookup[key(r)]
        v = recall(r,truth)
        scores = dict(zip(ARMS, map(float,v)))
        scores.update({c:scores[pr[c]] for c in ("selected","constant","shuffled")})
        scores["oracle"] = float(max(v))
        labels = truth[r["dataset"],r["domain"],r["qid"]]
        rank10 = ndcg(r["pools"]["base"][:10],labels)
        for arm in ARMS:
            assert r["pools"][arm][:10]==r["pools"]["base"][:10]
        if r["panel"]=="328":
            for arm in ("centroid","random"):
                pool = history[r["qid"]][arm]
                assert len(pool)==len(set(pool))==100 and pool[:80]==r["pools"]["base"][:80]
                scores[arm] = len(labels.intersection(pool))/len(labels)
            for arm in ("base","one_centroid","centroid","random"):
                results[name]["disagreement_minus_"+arm].append(record(r,scores["disagreement"]-scores[arm]))
        for k, val in scores.items():
            results[name][k].append(record(r,val))
            results[name]["selected_minus_"+k].append(record(r,scores["selected"]-val))
        results[name]["unchanged_direct_ndcg10"].append(record(r,rank10))
        for c in ("selected","constant","shuffled"):
            choices[name][c][pr[c]] += 1
        raw.append({k:r[k] for k in ("dataset","domain","qid","panel")} | dict(scores=scores,unchanged_ndcg10=rank10))
    panels = {p:{k:bootstrap(v) for k,v in stats.items()} for p,stats in results.items()}
    success = all(panels["reteco/"+p]["selected_minus_"+c]["point"]>0
                  for p in ("242","191") for c in ("constant","shuffled"))
    success &= all(panels["reteco/328"]["selected_minus_"+c]["point"]>=0 for c in ("constant","shuffled"))
    save(dest,dict(rows=raw,sha256=digest(raw),predictions_sha256=pred["sha256"],panels=panels,
                   choices=choices,passed=bool(success)))
    for p,m in panels.items():
        print(p,{k:round(m[k]["point"],5) for k in (*ARMS,"selected","constant","shuffled","oracle")},flush=True)
    print("gate",success)


def profile(root):
    """Replay inference without labels or re-encoding; time MuSiQue's original 192 queries."""
    frozen = checked(OUT/BP.format("predictions"))
    chosen = {key(r):r for r in frozen["rows"]}
    replay = [r for r in assessment(False) if r["dataset"]=="musique" and r["panel"]=="replay"]
    folder = root/"experiments/ordinary-nomination-confirmation-20261201/musique/encoder"
    encoding = load(folder/"summary.json")
    vectors = np.load(folder/"vectors-adapted.npy")
    qvec = {r["qid"]:v for r,v in zip(encoding["queries"],vectors,strict=True)}
    study = root/"experiments/query-data-coverage-20261130/confirmation/musique"
    with (study/"data/track1_tempo/musique/documents.jsonl").open(encoding="utf8") as stream:
        ids = [json.loads(l)["id"] for l in stream]
    doc_ix = {d:i for i,d in enumerate(ids)}
    corpus = np.load(study/f"emb/doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
    start = perf_counter()
    base = np.argsort(-(np.array([qvec[r["qid"]] for r in replay])@corpus.T),axis=1,kind="stable")[:,:100]
    base_seconds = perf_counter()-start
    assert all([ids[i] for i in hits]==r["pools"]["base"] for r,hits in zip(replay,base))
    start = perf_counter()
    vectors, spans = [], []
    model = frozen["models"]["ALL"]
    geom_time = 0.
    for r in replay:
        t = perf_counter()
        head = [doc_ix[d] for d in r["pools"]["base"]]
        docs = corpus[head]
        f = geometry(docs)
        z = (np.array(f)-model["mean"])/model["sd"]
        v = z@np.array(model["beta"])+model["intercept"]
        arm = ARMS[int(np.argmax([0.,*v]))]
        assert arm==chosen[key(r)]["selected"]
        geom_time += perf_counter()-t
        offset = len(vectors)
        if arm!="base":
            dirs = build_probes(r,qvec[r["qid"]].astype(float),docs[:5].astype(float))
            vectors.extend(dirs[:2] if arm=="disagreement" else dirs[2:3])
        spans.append((offset,len(vectors),arm))
    hits = search(corpus,vectors,120) if vectors else np.empty((0,120),int)
    for (lo,hi,arm),r in zip(spans,replay):
        if lo<hi:
            addition = (ids[i] for i in hits[lo:hi].T.flat)
            pool = list(dict.fromkeys([*r["pools"]["base"][:80],*addition]))[:100]
            assert pool==r["pools"][arm]
    more_seconds = perf_counter()-start
    data = dict(n=len(replay),additional_searches=len(vectors),base_cpu_seconds=base_seconds,
                selection_cpu_seconds=geom_time,selection_and_probes_cpu_seconds=more_seconds,
                encoder=encoding["query_profiles"]["adapted"],gpu=encoding["gpu"],
                query_batches_from_profile=True,additional_model_calls=0,additional_prompt_tokens=0,
                corpus=len(ids),threads=3,all_rankings_reproduced=True)
    write_json(OUT/"selective_probe_inference_cost_20261202.json",data)
    print(data,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oracle","prepare","freeze","grade","profile"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        {"oracle":oracle,"prepare":prepare,"freeze":freeze,"grade":grade,"profile":profile}[args.stage](args.root)
