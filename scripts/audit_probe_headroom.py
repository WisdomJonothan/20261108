"""Measure which new positives were already visible to the maintained voting heads."""
import argparse
from collections import Counter, defaultdict
from math import log2
from pathlib import Path

from check_head_release import label_bank
from confirm_reference_scale import load
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap


def audit(root, bank, out):
    packet = load(bank)
    assert packet["sha256"] == digest(packet["rows"])
    labels = label_bank(packet["rows"], root/"data/track1_tempo",None,"reteco")
    directory = Path(__file__).resolve().parents[1]/"results/analysis"
    heads = {}
    for n in (242,191):
        for r in load(directory/f"fifth_ranker_{n}_20261127.json.gz")["per_query"]:
            heads[n,r["domain"],r["qid"]] = r
    groups, counts = defaultdict(lambda:defaultdict(list)),defaultdict(Counter)
    for r in packet["rows"]:
        n,d,q = r["size"],r["domain"],r["qid"]
        g = labels[d,q]
        initial = set(r["pools"]["base"])
        acquired = g & (set(r["pools"]["disagreement"])-initial)
        h = heads[n,d,q]
        head = h["current"]
        assert all(len(s)==10 for s in h["sources"]) and len(h["sources"])==(4 if n==242 else 0)
        visible = set(head).union(*h["sources"])
        counts[n].update(dict(new_gold=len(acquired),in_head=len(acquired & set(head)),
                              in_voters_or_head=len(acquired & visible),
                              beyond_heads=len(acquired-visible),questions_beyond=int(bool(acquired-visible))))
        idcg = sum(1/log2(i+2) for i in range(min(10,len(g))))
        def best_swap(candidates, slots):
            if not candidates-set(head):
                return 0.
            return max([0.]+[1/log2(i+2)/idcg for i in slots if head[i] not in g])
        m = {"head_score":ndcg_at_k(head,g,10),
             "one_any":best_swap(acquired,range(10)),
             "one_bottom3":best_swap(acquired,range(7,10)),
             "one_any_novel":best_swap(acquired-visible,range(10)),
             "one_bottom3_novel":best_swap(acquired-visible,range(7,10))}
        previously_available = g & (initial|visible)
        def ideal(docs):
            return sum(1/log2(i+2) for i in range(min(10,len(docs))))/idcg
        m["union_oracle_gain"] = ideal(previously_available|acquired)-ideal(previously_available)
        for k,v in m.items():
            groups[n][k].append((d,q,v))
    result = {n:{k:bootstrap(v) for k,v in metrics.items()} for n,metrics in groups.items()}
    save(out,dict(counts=counts,panels=result,pool_sha256=packet["sha256"],
                  visible={"242":"four source top tens plus the current head",
                           "191":"current head only, source votes unavailable"}))
    for n,m in result.items():
        print(n,counts[n],{k:round(v["point"],6) for k,v in m.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root","pools","output"):
        cli.add_argument("--"+name,required=True,type=Path)
    a=cli.parse_args()
    audit(a.root,a.pools,a.output)
