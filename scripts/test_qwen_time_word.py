"""Paired diagnostic for the contribution of 'time' to a fixed retrieval instruction."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

from threadpoolctl import threadpool_limits

from check_head_release import label_bank
from confirm_reference_scale import load
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_qwen_embedding_backbone import INSTRUCTIONS,predict
from test_support_anchors import bootstrap


def grade(root, work, primary_path, control_path, output):
    from transformers import AutoTokenizer
    primary,control=load(primary_path),load(control_path)
    assert primary["model_sha256"] == control["model_sha256"]
    for packet in (primary,control):
        assert digest(packet["rows"]) == packet["sha256"]
    for domain,profile in primary["profiles"].items():
        assert profile["input_sha256"] == control["profiles"][domain]["input_sha256"]
        assert profile["document_vectors_sha256"] == control["profiles"][domain]["document_vectors_sha256"]
        assert profile["documents"] == control["profiles"][domain]["documents"]
    gold=label_bank(primary["rows"],root/"data/track1_tempo",None,"reteco")
    tokenizer=AutoTokenizer.from_pretrained(root/"models/qwen3-embedding-0.6b-97b0c61",local_files_only=True)
    full_text=set()
    for row in load(work/"inputs.private.json.gz")["rows"]:
        if row["size"] in (242,191):
            prompts=[f"Instruct: {s}\nQuery:{row['query']}" for s in
                     (INSTRUCTIONS["task"],control["instructions"]["without_time"])]
            ids=tokenizer([s[:51200] for s in prompts],verbose=False)["input_ids"]
            if max(map(len,ids))<=512 and max(map(len,prompts))<=51200:
                full_text.add((row["domain"],row["qid"]))
    pairs=defaultdict(lambda:defaultdict(list))
    changes=defaultdict(Counter)
    for a,b in zip(primary["rows"],control["rows"],strict=True):
        d,q,panel=a["domain"],a["qid"],a["size"]
        assert (d,q,panel)==(b["domain"],b["qid"],b["size"])
        assert a["rankings"]["adapted"]==b["rankings"]["adapted"]
        relevant=gold[d,q]
        for suffix in ("","_fusion"):
            with_time=a["rankings"]["task"+suffix]
            without=b["rankings"]["without_time"+suffix]
            arm="fusion" if suffix else "cosine"
            changes[panel][arm+"/ordering"]+=int(with_time!=without)
            changes[panel][arm+"/membership"]+=int(set(with_time)!=set(without))
            ndcg=ndcg_at_k(with_time,relevant,10)-ndcg_at_k(without,relevant,10)
            recall=(len(set(with_time)&relevant)-len(set(without)&relevant))/len(relevant)
            pairs[panel][arm+"/ndcg"].append((d,q,ndcg))
            pairs[panel][arm+"/recall"].append((d,q,recall))
            if (d,q) in full_text:
                pairs[panel][arm+"/complete_query_ndcg"].append((d,q,ndcg))
                pairs[panel][arm+"/complete_query_recall"].append((d,q,recall))
    summaries={n:{k:bootstrap(v) for k,v in m.items()} for n,m in pairs.items()}
    save(output,dict(primary_sha256=primary["sha256"],control_sha256=control["sha256"],
                     control_instruction=control["instructions"],panels=summaries,changes=changes,
                     profiles=control["profiles"],gpu=control["gpu"],setup_seconds=control["setup_seconds"]))
    for panel,metrics in summaries.items():
        print(panel,metrics["fusion/ndcg"]["point"],metrics["fusion/ndcg"]["ci95"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    for flag in ("root","work","primary","frozen","output"):
        parser.add_argument("--"+flag,type=Path,required=flag in ("root","work","frozen"))
    a=parser.parse_args()
    with threadpool_limits(limits=1):
        if a.stage=="predict":
            assert INSTRUCTIONS["task"].count("time ")==1
            predict(a.root,a.work,a.frozen,{"without_time":INSTRUCTIONS["task"].replace("time ","")})
        else:
            grade(a.root,a.work,a.primary,a.frozen,a.output)
