"""Fix the query tokens and test how the authored and quoted portions affect retrieval."""
import argparse
from collections import Counter, defaultdict
from html import unescape
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_pairwise_replacement_v2 import strip_html
from check_head_release import label_bank
from confirm_reference_scale import file_hash, load
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest
from test_deep_nominations import save
from test_support_anchors import bootstrap
from train_step_query_adapter import PREFIX


CONTEXT_ARMS = ("full", "authored", "background", "spaced")
ARMS = (*CONTEXT_ARMS, "separate", "adapted")


def segments(raw):
    title, _, body = raw.partition("\n")
    words, roles = [], []
    quotes, paragraphs = [], []
    quote = paragraph = pre = li = None

    def append(piece, owner):
        for word in unescape(piece).split():
            words.append(word)
            roles.append(owner)

    append(strip_html(title), "title")
    for piece in re.split("(<[^>]+>)", body):
        tag = re.match(r"<\s*(/?)\s*(blockquote|pre|li|p)\b", piece, re.I)
        if tag:
            closing, name = tag.group(1), tag.group(2).lower()
            if name == "blockquote":
                if closing:
                    quote = None
                else:
                    quote = len(quotes)
                    quotes.append([])
            elif name == "pre":
                pre = None if closing else True
            elif name in ("p","li") and quote is None and pre is None:
                if name == "li":
                    li = None if closing else len(paragraphs)
                    if not closing:
                        paragraphs.append([])
                elif li is None:
                    paragraph = None if closing else len(paragraphs)
                    if not closing:
                        paragraphs.append([])
        elif piece and not piece.startswith("<"):
            block = li if li is not None else paragraph
            owner = "context"
            if quote is not None:
                quotes[quote].extend(unescape(piece).split())
            elif pre is None and block is not None:
                paragraphs[block].extend(unescape(piece).split())
                owner = block
            append(piece, owner)
    focus = {i for i, p in enumerate(paragraphs) if len(p) >= 4 and "?" in " ".join(p)}
    clean = " ".join(words)
    # Literal characters in malformed markup are handled by the reference cleaner.
    expected = " ".join(strip_html(raw).split())
    if clean != expected:
        return expected, [], False, "character_alignment"
    classes = ["ask" if role in focus else role if role == "title" else "context" for role in roles]
    recognized = bool(focus) and any(len(q) >= 8 for q in quotes)
    return clean, classes, recognized, "no_quote_or_ask"


def prepare(tokenizer, raw):
    clean, roles, structure, reason = segments(raw)
    txt = PREFIX + clean
    tokens = tokenizer(txt, return_offsets_mapping=True, truncation=False, verbose=False)
    ids = tokens["input_ids"]
    char_roles = np.zeros(len(txt), dtype=np.int8)
    for match, role in zip(re.finditer(r"\S+", clean), roles):
        kind = {"title": 1, "ask": 2, "context": 0}[role]
        char_roles[len(PREFIX)+match.start():len(PREFIX)+match.end()] = kind
    classes = [3 if lo == hi or lo < len(PREFIX) else int(char_roles[lo])
               for lo, hi in tokens["offset_mapping"]]
    full_ask = classes.count(2)
    if len(ids) > 512:
        ids, classes = ids[:511]+ids[-1:], classes[:511]+classes[-1:]
    c = np.asarray(classes)
    ask = np.flatnonzero(c == 2)
    background = np.flatnonzero(c == 0)
    body = np.flatnonzero((c == 0) | (c == 2))
    active = structure and len(ask) > 0 and len(background) >= len(ask)
    if structure:
        reason = "active" if active else "ask_truncated" if not len(ask) else "insufficient_background"
    masks = {"full": np.ones(len(ids), dtype=bool)}
    if active:
        shared = (c == 3) | (c == 1)
        masks["authored"] = shared | (c == 2)
        # Choose the nearest distinct neutral tokens to any ask token, then position.
        nearest = np.abs(background[:, None] - ask).min(axis=1)
        take = background[np.argsort(nearest, kind="stable")[:len(ask)]]
        masks["background"] = shared.copy()
        masks["background"][take] = True
        take = body[np.floor((np.arange(len(ask))+.5)*len(body)/len(ask)).astype(int)]
        masks["spaced"] = shared.copy()
        masks["spaced"][take] = True
        assert len({int(masks[k].sum()) for k in ("authored", "background", "spaced")}) == 1
    else:
        masks.update({k: masks["full"] for k in CONTEXT_ARMS[1:]})
    info = dict(structure=bool(structure),reason=reason,active=bool(active),tokens=len(ids),
                original_tokens=len(tokens["input_ids"]),ask_total=full_ask,ask_visible=len(ask),
                retained=int(masks["authored"].sum()))
    return ids, masks, info


def encode(net, tokenizer, rows, compressed, device, batch_size=4):
    import torch
    from torch.nn.functional import normalize

    names = ["separate"] if compressed else CONTEXT_ARMS
    result = defaultdict(dict)
    profile = Counter()
    order = sorted(range(len(rows)), key=lambda i:len(rows[i][0]))
    if compressed:
        order = [i for i in order if rows[i][2]["active"]]
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.inference_mode():
        for begin in range(0,len(order),batch_size):
            ix = order[begin:begin+batch_size]
            inputs = []
            for i in ix:
                ids, masks, _ = rows[i]
                if compressed:
                    ids = np.asarray(ids)[masks["authored"]].tolist()
                inputs.append({"input_ids":ids})
            padded = tokenizer.pad(inputs,padding=True,return_tensors="pt").to(device)
            hidden = net(**padded).last_hidden_state.float()
            profile["padded_tokens"] += padded.input_ids.numel()
            profile["tokens"] += int(padded.attention_mask.sum().item())
            profile["calls"] += 1
            profile["inputs"] += len(ix)
            for name in names:
                if compressed:
                    mask = padded.attention_mask
                else:
                    shape = tuple(padded.attention_mask.shape)
                    mat = np.zeros(shape, dtype=np.bool_)
                    for j,i in enumerate(ix):
                        mask = rows[i][1][name]
                        mat[j,:len(mask)] = mask
                    mask = torch.tensor(mat,device=device)
                vectors = normalize((hidden*mask.unsqueeze(-1)).sum(dim=1)/mask.sum(dim=1,keepdim=True),dim=1)
                result[name].update(zip(ix,vectors.cpu().numpy()))
    torch.cuda.synchronize(device)
    profile.update(seconds=perf_counter()-start,allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
    return result,profile


def predict(root, frozen):
    import torch
    from transformers import AutoModel,AutoTokenizer
    gpu=torch.device("cuda",torch.cuda.current_device())
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.26,gpu)
    model=root/"models/mxbai-embed-large-v1"
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert tokenizer.padding_side=="right" and tokenizer.is_fast
    source=root/"experiments/deep-nomination-20261201/inputs.private.json.gz"
    rows=[r for r in load(source)["rows"] if r["size"] in (242,191)]
    raw={}
    domains=defaultdict(list)
    for i,r in enumerate(rows):
        domains[r["domain"]].append(i)
    for d in domains:
        with (root/"data/track1_tempo"/d/"examples_train.jsonl").open(encoding="utf8") as f:
            for line in f:
                entry=json.loads(line)
                raw[d,entry["id"]]=entry["query"]
    started=perf_counter()
    inputs=[prepare(tokenizer,raw[r["domain"],r["qid"]]) for r in rows]
    for r,(ids,masks,info) in zip(rows,inputs,strict=True):
        original=" ".join(strip_html(raw[r["domain"],r["qid"]]).split())
        assert tokenizer(PREFIX+original,truncation=True,max_length=512)["input_ids"]==ids
    prep_s=perf_counter()-started
    started=perf_counter()
    net=AutoModel.from_pretrained(model,local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").to(gpu).eval()
    torch.cuda.synchronize()
    load_s=perf_counter()-started
    banks,common=encode(net,tokenizer,inputs,False,gpu)
    sep,cost=encode(net,tokenizer,inputs,True,gpu)
    banks["separate"]=sep["separate"]
    output=[]
    rank_s=0.
    for domain,index in domains.items():
        with (root/"data/track1_tempo"/domain/"documents.jsonl").open(encoding="utf8") as f:
            pos={json.loads(line)["id"]:j for j,line in enumerate(f)}
        docs=np.load(root/"emb"/f"doc_emb_mxbai_{len(pos)}.npy",mmap_mode="r")
        start=perf_counter()
        for i in index:
            r=rows[i]
            pool=r["top100"]
            vec=docs[[pos[k] for k in pool]].astype(np.float32)
            assert np.allclose(np.linalg.norm(vec,axis=1),1,atol=.005)
            ranks={"adapted":pool[:10]}
            for name in ARMS[:-1]:
                query=banks[name].get(i,banks["full"][i])
                ranks[name]=[pool[j] for j in np.argsort(-(vec@query),kind="stable")[:10]]
            if not inputs[i][2]["active"]:
                assert all(ranks[name]==ranks["full"] for name in ARMS[:-1])
            output.append({k:r[k] for k in ("size","domain","qid")}|dict(info=inputs[i][2],rankings=ranks))
        rank_s+=perf_counter()-start
    assert len(output)==433
    save(frozen,dict(rows=output,sha256=digest(output),model_sha256=file_hash(model/"model.safetensors"),
         gpu=torch.cuda.get_device_name(),common=common,compressed=cost,prepare_seconds=prep_s,
         model_load_seconds=load_s,rank_seconds=rank_s,api_calls=0,generated_tokens=0))
    print("frozen",digest(output),common,cost,flush=True)


def grade(root,frozen,output):
    p=load(frozen)
    assert p["sha256"]==digest(p["rows"])
    gold=label_bank(p["rows"],root/"data/track1_tempo",None,"reteco")
    groups=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    for r in p["rows"]:
        d,q,n,info=r["domain"],r["qid"],r["size"],r["info"]
        g=gold[d,q]
        assert g
        counts[n][info["reason"]]+=1
        counts[n]["truncated"]+=int(info["tokens"]<info["original_tokens"])
        if info["structure"]:
            counts[n]["structural_ask_tokens"]+=info["ask_total"]
            counts[n]["structural_truncated_ask_tokens"]+=info["ask_total"]-info["ask_visible"]
            counts[n]["structural_queries_with_truncated_ask"]+=int(info["ask_total"]>info["ask_visible"])
        cohorts=[str(n)]
        if info["active"]:
            cohorts.append(str(n)+"_active")
            counts[n]["active/"+d]+=1
        for metric,fn in (("ndcg",lambda s:ndcg_at_k(s,g,10)),("recall",lambda s:len(set(s)&g)/len(g))):
            vals={k:fn(v) for k,v in r["rankings"].items()}
            for k,v in vals.items():
                delta=vals["authored"]-v
                for cohort in cohorts:
                    groups[cohort][k+"/"+metric].append((d,q,v))
                    groups[cohort]["authored_minus_"+k+"/"+metric].append((d,q,delta))
                if metric=="ndcg":
                    counts[n][k+"/improved"]+=int(delta>0)
                    counts[n][k+"/declined"]+=int(delta<0)
    panels={n:{k:bootstrap(v) for k,v in m.items()} for n,m in groups.items()}
    eligible=all(panels[n]["authored_minus_"+k+"/ndcg"]["point"]>0 for n in ("242","191")
                 for k in ("full","background","separate")) and max(
                     panels[n]["authored_minus_full/ndcg"]["point"] for n in ("242","191"))>=.005
    save(output,{k:v for k,v in p.items() if k!="rows"}|dict(panels=panels,counts=counts,eligible=eligible))
    print({n:round(m["authored_minus_full/ndcg"]["point"],6) for n,m in panels.items()},
          "eligible",eligible,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("predict","grade"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage=="predict":
            predict(args.root,args.frozen)
        else:
            grade(args.root,args.frozen,args.output)
