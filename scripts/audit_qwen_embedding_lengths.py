"""Count actual truncation on the documents used for the fixed-backbone comparison."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

from transformers import AutoTokenizer

from confirm_reference_scale import load
from test_deep_nominations import save
from test_qwen_embedding_backbone import INSTRUCTIONS


def lengths(tokenizer, texts):
    result = []
    for start in range(0, len(texts), 64):
        batch = [text[:51200] for text in texts[start:start+64]]
        encoded = tokenizer(batch, truncation=False, padding=False, verbose=False)
        result.extend(map(len, encoded["input_ids"]))
    return result


def summary(counts):
    return dict(inputs=len(counts), raw_tokens=sum(counts), encoded_tokens=sum(min(n, 512) for n in counts),
                truncated=sum(n > 512 for n in counts), exact_cap=sum(n == 512 for n in counts))


def main(root, work, output):
    begun = perf_counter()
    native = load(work/"inputs.private.json.gz")["rows"]
    groups = defaultdict(list)
    for row in native:
        if row["size"] in (242, 191):
            groups[row["domain"]].append(row)
    tokenizers = {name: AutoTokenizer.from_pretrained(root/"models"/model, local_files_only=True)
                  for name,model in (("qwen","qwen3-embedding-0.6b-97b0c61"),("mxbai","mxbai-embed-large-v1"))}
    profiles = {}
    for domain, rows in sorted(groups.items()):
        selected = {doc for r in rows for doc in r["top100"]}
        contents = {}
        with (root/"data/track1_tempo"/domain/"documents.jsonl").open(encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                if doc["id"] in selected:
                    contents[doc["id"]] = doc["content"]
        assert contents.keys() == selected
        docs = [contents[k] for k in sorted(contents)]
        counts = {name: lengths(tok,docs) for name,tok in tokenizers.items()}
        profile = dict(documents={name:summary(v) for name,v in counts.items()},
                       char_guard=sum(len(doc)>51200 for doc in docs),
                       joint_truncation=Counter(f"mxbai={int(a>512)},qwen={int(b>512)}"
                                               for a,b in zip(counts["mxbai"],counts["qwen"],strict=True)))
        profile["queries"] = {arm:summary(lengths(tokenizers["qwen"],
                                           [f"Instruct: {instruction}\nQuery:{r['query']}" for r in rows]))
                              for arm,instruction in INSTRUCTIONS.items()}
        profiles[domain] = profile
        print(domain,len(docs),flush=True)
    save(output,dict(profiles=profiles,elapsed_seconds=perf_counter()-begun))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root","work","output"):
        parser.add_argument("--"+key,required=True,type=Path)
    args = parser.parse_args()
    main(args.root,args.work,args.output)
