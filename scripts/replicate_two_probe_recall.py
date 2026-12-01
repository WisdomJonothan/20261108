"""Repeat retrieval with the stored adapters and identical displaced documents."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from test_two_probe_recall import build_probes, search


SEEDS = (431, 432, 433)


def archived_rows(path):
    # This bank contains thirteen top-1000 lists per question. Decode one row at a time.
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        assert f.read(9) == '{"rows":['
        buf = ""
        while True:
            if not buf:
                buf = f.read(1 << 19)
            if buf.startswith("]"):
                break
            if buf.startswith(","):
                buf = buf[1:]
            try:
                item, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                more = f.read(1 << 19)
                if not more:
                    raise
                buf += more
                continue
            yield item
            buf = buf[end:]


def predict(root, work, output):
    base = root/"experiments/query-data-coverage-20261130"
    folder = work/"two-probe-seeds"
    folder.mkdir(exist_ok=True)
    original = load(work/"two-probe.json.gz")
    refs = {(r["domain"],r["qid"]):r["pools"] for r in original["rows"]}
    groups = defaultdict(list)
    for r in archived_rows(base/"retrieval-ranks.json.gz"):
        if r["dataset"]=="reteco" and r["size"] in (242,191):
            ranks = {s:r["rankings"][f"large_e8_s{s}"][:120] for s in SEEDS}
            groups[r["domain"]].append((r["qid"],r["size"],ranks))
    meta = load(base/"merged-vectors/summary.json")["queries"]
    ix = {(r["domain"],r["qid"]):i for i,r in enumerate(meta) if r["dataset"]=="reteco"}
    qs = {s:np.load(base/f"seed{s}/vectors-large_e8.npy",mmap_mode="r") for s in SEEDS}
    records, profiles = [], {}
    for d, group in sorted(groups.items()):
        path = folder/(d+".json.gz")
        if not path.exists():
            start = perf_counter()
            with (root/"data/track1_tempo"/d/"documents.jsonl").open(encoding="utf-8") as f:
                ids = [json.loads(line)["id"] for line in f]
            idx = {k:i for i,k in enumerate(ids)}
            corpus = np.load(root/"emb"/f"doc_emb_mxbai_{len(ids)}.npy",mmap_mode="r")
            rows = []
            for seed in SEEDS:
                probes = []
                for q,n,bank in group:
                    vec = qs[seed][ix[d,q]].astype(float)
                    pos = [idx[k] for k in bank[seed]]
                    assert np.max(np.diff(corpus[pos].astype(float)@vec)) < .0001
                    probes.extend(build_probes(dict(domain=d,qid=q),vec,corpus[pos[:5]].astype(float)))
                response = search(corpus,probes,120).reshape(len(group),6,120)
                for (q,n,bank),hits in zip(group,response,strict=True):
                    base_ids = bank[seed][:100]
                    arms = {"base":base_ids}
                    streams = {"dense":bank[seed][100:]}
                    for name,branches in (("disagreement",(0,1)),("centroid",(2,3)),
                                          ("random",(4,5)),("one_centroid",(2,))):
                        stream = list(dict.fromkeys(ids[j] for j in hits[list(branches)].T.flat))
                        streams[name] = stream
                        arms[name] = list(dict.fromkeys(base_ids[:80]+stream))[:100]
                    if seed==431:
                        assert arms == refs[d,q]
                    baseline = set(base_ids)
                    kept = [k for k in arms["disagreement"] if k in baseline]
                    for name in ("dense","centroid","random"):
                        add = [k for k in streams[name] if k not in baseline][:100-len(kept)]
                        assert len(add)+len(kept)==100
                        arms["matched_"+name] = kept+add
                    rows.append(dict(domain=d,qid=q,size=n,seed=seed,pools=arms))
                print(d,seed,flush=True)
            save(path,dict(rows=rows,sha256=digest(rows),seconds=perf_counter()-start))
        block = load(path)
        assert digest(block["rows"])==block["sha256"]
        profiles[d] = block["seconds"]
        records.extend(block["rows"])
    assert len(records)==433*3
    save(output,dict(rows=records,sha256=digest(records),seconds=profiles))


def grade(root,frozen,out):
    p = load(frozen)
    assert digest(p["rows"])==p["sha256"]
    gold = label_bank(p["rows"],root/"data/track1_tempo",None,"reteco")
    across, by_seed = defaultdict(list), defaultdict(list)
    for r in p["rows"]:
        d,q,n,s = (r[k] for k in ("domain","qid","size","seed"))
        g = gold[d,q]
        base = set(r["pools"]["base"])
        primary = set(r["pools"]["disagreement"])
        for arm,docs in r["pools"].items():
            docs = set(docs)
            if arm.startswith("matched"):
                assert base-docs == base-primary
            metrics = dict(recall=len(g&docs)/len(g), advantage=(len(g&primary)-len(g&docs))/len(g),
                           entrants=len(docs-base),relevant_entrants=len((docs-base)&g))
            for m,v in metrics.items():
                across[n,arm,m,d,q].append(v)
                by_seed[n,str(s),arm+"/"+m].append((d,q,v))
    for (n,arm,m,d,q),v in across.items():
        assert len(v)==3
        by_seed[n,"mean",arm+"/"+m].append((d,q,float(np.mean(v))))
    panels = defaultdict(lambda:defaultdict(dict))
    for (n,s,name),obs in by_seed.items():
        panels[n][s][name] = bootstrap(obs)
    save(out,dict(panels=panels,sha256=p["sha256"],seconds=p["seconds"]))
    for n,scores in panels.items():
        print(n,{s:v["base/advantage"]["point"] for s,v in scores.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("predict","grade"))
    for key in ("root","work","frozen","output"):
        cli.add_argument("--"+key,type=Path,required=key in ("root","frozen"))
    a = cli.parse_args()
    with threadpool_limits(limits=3):
        if a.stage == "predict":
            predict(a.root,a.work,a.frozen)
        else:
            grade(a.root,a.frozen,a.output)
