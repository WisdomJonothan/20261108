"""Freeze and read equal-size cutoff slates from two candidate provenances."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

from build_maintained_shortlists import read_text
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright, key, native
from eval_novel_displacement import features
from lib_reteco import load_examples
from score_query_fusion_ce import digest


MODEL_SHA = "5518577ec411e854485f0424a67dd93729a17c1f9f500200f4ce3438ee3477e1"
TOKENIZER_SHA = "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"
SLATES = ("newcomer_priority", "mixed")
SHORT_CONTEXT = 4096


def alternating(docs, ce, source):
    ce_list = sorted(docs, key=ce.__getitem__)
    source_list = sorted(docs, key=lambda d: (source[d], ce[d]))
    return list(dict.fromkeys(d for pair in zip(ce_list, source_list, strict=True) for d in pair))


def document_slates(row, archived):
    ce = {d: i for i,d in enumerate(row["docs"], 1)}
    source = dict(zip(row["docs"], row["retrieval"], strict=True))
    outsiders = set(row["docs"]) - set(row["base"])
    novel = set(row["novel"])
    new = alternating(novel, ce, source)
    old = alternating(outsiders - novel, ce, source)
    if len(outsiders) != 90 or row["base"] != archived["base"] or row["docs"] != archived["docs"]:
        raise ValueError("The previous cutoff candidates or ranking changed")
    slates = {"newcomer_priority": (new + old)[:4],
              "mixed": (new[:2] + old[:2] + new[2:] + old[2:])[:4]}
    if any(len(set(s)) != 4 or not set(s) <= outsiders for s in slates.values()):
        raise ValueError("A shortlist must nominate four distinct outsiders")
    union = list(dict.fromkeys([row["base"][9], *(d for slate in slates.values() for d in slate)]))
    return dict(domain=row["domain"], qid=row["qid"], base=row["base"], novel=row["novel"],
                component=row.get("component"), corpus_sha256=row.get("corpus_sha256"),
                ce={d: ce[d] for d in union}, slates=slates, documents=union, outsiders=sorted(outsiders),
                fixed_edit=bool(archived["fixed_slot"] is not None))


def freeze(args):
    start = perf_counter()
    older = load(args.previous)
    native_rows = native(argparse.Namespace(work=args.native_work), load(args.native_source), features)
    bright_rows = bright(argparse.Namespace(work=args.bright_work), load(args.bright_source), features)
    out, local, checks = {}, [], {}
    for name, rows in (("reteco", native_rows), ("bright", bright_rows)):
        earlier = older["datasets"][name]
        if digest(earlier["rows"]) != earlier["rows_sha256"]:
            raise ValueError("The earlier archive's prediction hash changed")
        lookup = {key(r):r for r in earlier["rows"]}
        if len(lookup) != len(rows):
            raise ValueError("Unexpected scope for the equal-budget cutoff replay")
        roster = [document_slates(r, lookup[key(r)]) for r in rows]
        out[name] = roster
        groups = defaultdict(list)
        for r in roster:
            groups[r["domain"]].append(r)
        for domain, cohort in groups.items():
            if name == "reteco":
                ids, text = load_examples(args.native_data/domain, "train")
                questions = dict(zip(map(str, ids), text, strict=True))
                source = args.native_data/domain/"documents.jsonl"
            else:
                folder = args.bright_work/domain
                questions = {str(r["id"]):r["query"] for r in
                             json.loads((folder/"queries.private.json").read_text(encoding="utf-8"))}
                source = folder/"data"/"track1_tempo"/domain/"documents.jsonl"
            wanted = {d for r in cohort for d in r["documents"]}
            documents = read_text(source, wanted)
            domain_key = f"{name}-{domain}"
            folder = args.fixture.parent/"corpus"/domain_key
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/"documents.jsonl"
            with path.open("x", encoding="utf-8") as output:
                for d in sorted(documents):
                    output.write(json.dumps(dict(id=d, content=documents[d]), ensure_ascii=False) + "\n")
            checks[domain_key] = file_sha(path)
            for r in cohort:
                local.append(dict(dataset=name, domain=domain, qid=r["qid"], group=domain_key,
                                  docs=r["documents"], query=questions[str(r["qid"])]))
            print(name, domain, len(local), flush=True)
    save(args.fixture, dict(rows=local))
    save(args.output, dict(datasets=out, rows_sha256=digest(out), corpus=checks, fixture_sha256=file_sha(args.fixture),
                          scores_from=file_sha(args.previous), elapsed_seconds=perf_counter()-start))


def measure(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    from benchmark_pairwise_replacement_v2 import terms
    from run_qwen3_rerank import PREFIX, SUFFIX
    from score_specialist_shortlists import TEMPORAL_INSTRUCT, evidence

    start = perf_counter()
    lock, packet = load(args.lock), load(args.fixture)
    if (file_sha(args.fixture) != lock["fixture_sha256"] or digest(lock["datasets"]) != lock["rows_sha256"]
        or file_sha(args.model/"model.safetensors") != MODEL_SHA or file_sha(args.model/"tokenizer.json") != TOKENIZER_SHA):
        raise ValueError("The fixture or original Yuanbao weights changed")
    verify = {(dataset, *key(row)):row["documents"] for dataset, cohort in lock["datasets"].items() for row in cohort}
    rows = packet["rows"]
    if len(verify) != len(rows) or any(r["docs"] != verify[r["dataset"], *key(r)] for r in rows):
        raise ValueError("The reader input does not match every frozen shortlist")
    identity = dict(lock=file_sha(args.lock), model=MODEL_SHA, tokenizer=TOKENIZER_SHA, batch=args.batch,
                    code=file_sha(Path(__file__)), instruction=TEMPORAL_INSTRUCT, dtype="bfloat16",
                    torch=str(torch.__version__), transformers=__version__, hardware=torch.cuda.get_device_name())
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16).to("cuda").eval()
    yes, no = [tokenizer.encode(s, add_special_tokens=False) for s in ("yes", "no")]
    if len(yes) != 1 or len(no) != 1 or yes == no:
        raise ValueError("Yuanbao needs distinct one-token decisions")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    args.checkpoint.mkdir(parents=True, exist_ok=True)
    measured, costs = [], []
    for group, local in groups.items():
        path = args.checkpoint/f"{group}.json.gz"
        if path.exists():
            record = load(path)
            accepted = [identity]
            if args.resume_code_sha:
                accepted.append(identity | {"code":args.resume_code_sha})
            if record["identity"] not in accepted or digest(record["rows"]) != record["rows_sha256"]:
                raise ValueError("A partial score bank belongs to a different run")
        else:
            corpus_path = args.fixture.parent/"corpus"/group/"documents.jsonl"
            if file_sha(corpus_path) != lock["corpus"][group]:
                raise ValueError("The staged reading corpus changed")
            corpus = read_text(corpus_path, {d for r in local for d in r["docs"]})
            prompts = []
            for r in local:
                q = r["query"]
                vocab = terms(q)
                for doc in r["docs"]:
                    passage = evidence(corpus[doc], vocab, "dispersed")
                    prompts.append(f"{PREFIX}<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {q}\n<Document>: {passage}{SUFFIX}")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            values, individual = [], []
            batch_count = long_singletons = 0
            with torch.inference_mode():
                for i in range(0,len(prompts),args.batch):
                    subset = prompts[i:i+args.batch]
                    encoded = tokenizer(subset, padding=True, add_special_tokens=False, return_tensors="pt")
                    lengths = encoded["attention_mask"].sum(1).tolist()
                    if max(lengths) > model.config.max_position_embeddings:
                        raise ValueError("A frozen reading input exceeds the checkpoint context")
                    individual.extend(lengths)
                    if max(lengths) <= SHORT_CONTEXT:
                        batches = [(list(range(len(subset))),encoded)]
                    else:
                        long_rows = [j for j,length in enumerate(lengths) if length > SHORT_CONTEXT]
                        short_rows = [j for j,length in enumerate(lengths) if length <= SHORT_CONTEXT]
                        parts = ([short_rows] if short_rows else []) + [[j] for j in long_rows]
                        long_singletons += len(long_rows)
                        torch.cuda.empty_cache()
                        batches = [(part,tokenizer([subset[j] for j in part],padding=True,
                                                   add_special_tokens=False,return_tensors="pt")) for part in parts]
                    batch_values = [None]*len(subset)
                    for positions, batch in batches:
                        logits = model(**batch.to("cuda"), use_cache=False, logits_to_keep=1).logits[:,-1].float()
                        for j, value in zip(positions,(logits[:,yes[0]]-logits[:,no[0]]).cpu().tolist(),strict=True):
                            batch_values[j]=value
                        batch_count+=1
                    values.extend(batch_values)
            torch.cuda.synchronize()
            cost = dict(group=group, dataset=local[0]["dataset"], queries=len(local), calls=len(values),
                        tokens=sum(individual), max_tokens=max(individual), batches=batch_count,
                        long_singletons=long_singletons,
                        seconds=perf_counter()-tick, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                        reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            exported, offset = [], 0
            for r in local:
                end = offset + len(r["docs"])
                exported.append({k:r[k] for k in ("dataset","domain","qid")}
                                | dict(logits=dict(zip(r["docs"], values[offset:end], strict=True)),
                                       tokens=dict(zip(r["docs"], individual[offset:end], strict=True))))
                offset=end
            record=dict(rows=exported, rows_sha256=digest(exported), identity=identity, cost=cost)
            save(path, record)
        measured.extend(record["rows"])
        costs.append(record["cost"])
        print(group, len(measured), "/", len(rows), flush=True)
    save(args.output, dict(rows=measured, rows_sha256=digest(measured), identity=identity,
                          costs=costs, resume_code_sha=args.resume_code_sha,
                          wall_seconds=perf_counter()-start, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage",required=True)
    for stage, run, names in (
        ("freeze",freeze,("native-source","bright-source","native-work","bright-work","native-data","previous")),
        ("measure",measure,("lock","model","checkpoint")),
    ):
        p = sub.add_parser(stage)
        for f in (*names,"fixture","output"):
            p.add_argument("--"+f,type=Path,required=True)
        if stage=="measure":
            p.add_argument("--batch",type=int,default=24)
            p.add_argument("--resume-code-sha",help="Verified previous scorer digest, for identical completed groups")
        p.set_defaults(run=run)
    args=cli.parse_args()
    if args.output.exists() or (args.stage=="freeze" and args.fixture.exists()):
        cli.error("Use fresh output paths")
    args.run(args)


if __name__=="__main__":
    main()
