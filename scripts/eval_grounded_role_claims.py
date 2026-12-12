"""Compare explicit support and topical relevance on reviewed source excerpts."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from conditional_residual_retrieval import file_sha, save
from eval_temporal_query_contrast import score_qwen_variants
from score_query_fusion_ce import digest


CLAIMS = {
    "bitcoin": (
        "Mt. Gox filed for bankruptcy in 2014.",
        "Mt. Gox filed for bankruptcy in 2010.",
    ),
    "cardano": (
        "The October 31 development report described Hydra v1 as production-ready.",
        "The November 5 development report described Hydra v1 as production-ready.",
    ),
    "economics": (
        "The Civil War discussion describes Greenbacks as paper money printed during the 1860s.",
        "The Civil War discussion describes Greenbacks as paper money printed during the 1880s.",
    ),
    "genealogy": (
        "The passage says there were no Canada–U.S. border-entry records before 1895.",
        "The passage says there were no Canada–U.S. border-entry records before 1905.",
    ),
    "history": (
        "The study estimates Rome's Gini index at 0.46 and Han China's at 0.48.",
        "The study estimates Rome's Gini index at 0.48 and Han China's at 0.46.",
    ),
    "hsm": (
        "The dates around 1400–1410 identify a German version of the diving-bell tale.",
        "The dates around 1400–1410 identify when the diving bell was invented.",
    ),
    "iota": (
        "A permanode enables indefinite storage of the Tangle's transaction history.",
        "A local snapshot enables indefinite storage of the Tangle's transaction history.",
    ),
    "law": (
        "The next-business-day deadline concerns making the listed electronic deposits available.",
        "The next-business-day deadline concerns completing the listed electronic transfers.",
    ),
    "monero": (
        "The shared key image example concerns an enote received before a fork and spent after the fork on both branches.",
        "The shared key image example concerns an enote received after a fork and spent after the fork on both branches.",
    ),
    "politics": (
        "The passage gives nearly two months as the duration of the longest cited Speaker election.",
        "The passage gives nearly two months as the mandatory time limit for a Speaker election.",
    ),
    "quant": (
        "The method discounts projected dividend payments to the present date.",
        "The method requires exactly ten years of historical dividend payments.",
    ),
    "travel": (
        "The compensation described is conditional on the cancelled flight departing from the EU.",
        "The compensation described is conditional on the cancelled flight arriving in the EU.",
    ),
    "workplace": (
        "Rotating the meeting time helps avoid repeatedly inconveniencing the same person.",
        "Keeping one fixed meeting time helps avoid repeatedly inconveniencing the same person.",
    ),
}
SUPPORT = ("Given a claim, retrieve a passage that explicitly supports the stated event and time relation. "
           "The same date or duration associated with a different event is insufficient.")
GENERIC = ("Given a claim, retrieve a passage that explicitly supports the stated facts. "
           "Repeating words from the claim or discussing a related case is insufficient.")


def source_rows(args):
    annotations = json.loads(args.review.read_text(encoding="utf-8"))
    if file_sha(args.source) != annotations["source_sha256"]:
        raise ValueError("Mismatch with the reviewed, source-grounded packet")
    private = json.loads(args.source.read_text(encoding="utf-8"))["pairs"]
    return {r["domain"]:(r,private[r["source_index"]]["normalized_document"]) for r in annotations["rows"]}


def freeze(args):
    rows = []
    from run_qwen3_rerank import INSTRUCT

    for d,(row, body) in source_rows(args).items():
        spans = row["evidence_spans"]
        start = max(0, min(s["start"] for s in spans)-480)
        end = min(len(body), max(s["end"] for s in spans)+620)
        pos, alternative = CLAIMS[d]
        rows.append(dict(domain=d, qid=row["qid"], docid=row["docid"], role=row["role"],
                         supported=pos, unsupported=alternative, start=start, end=end,
                         excerpt_sha256=digest(body[start:end])))
    instructions = (dict(generic_support=GENERIC) if args.generic_control
                    else dict(topical=INSTRUCT, explicit_support=SUPPORT))
    save(args.output, dict(rows=rows, rows_sha256=digest(rows), review_sha256=file_sha(args.review),
                          instructions=instructions))


def run(args):
    import gzip

    start = perf_counter()
    with gzip.open(args.frozen,"rt",encoding="utf-8") as stream:
        p = json.load(stream)
    if digest(p["rows"]) != p["rows_sha256"] or p["review_sha256"] != file_sha(args.review):
        raise ValueError("A frozen role claim or input changed")
    pairs = []
    originals = source_rows(args)
    for r in p["rows"]:
        linked, body = originals[r["domain"]]
        excerpt = body[r["start"]:r["end"]]
        if linked["docid"] != r["docid"] or digest(excerpt) != r["excerpt_sha256"]:
            raise ValueError("The reviewed excerpt changed")
        pairs.extend([(r["supported"],excerpt),(r["unsupported"],excerpt)])
    profiles = {}
    values = score_qwen_variants(args.model,dict.fromkeys(p["instructions"],pairs),
                                 p["instructions"],3,device="cuda",precision="bfloat16",profiles=profiles)
    arms = {}
    for name,(scores,_) in values.items():
        if len(scores) != len(pairs):
            raise ValueError("A supported or unsupported claim was not scored")
        items = [dict(row,supported_score=a,unsupported_score=b,preference=float(a>b)+.5*float(a==b),
                      signed_accuracy=(int(a>0)+int(b<0))/2)
                 for row,a,b in zip(p["rows"],scores[::2],scores[1::2],strict=True)]
        arms[name] = dict(rows=items, preferences=sum(r["preference"] for r in items),
                          mean_margin=mean(r["supported_score"]-r["unsupported_score"] for r in items),
                          signed_accuracy=mean(r["signed_accuracy"] for r in items))
        print(name, arms[name]["preferences"], "/", len(items), "role preferences",flush=True)
    save(args.output,dict(arms=arms,profiles=profiles,frozen_sha256=file_sha(args.frozen),
                         model_sha256=file_sha(args.model/"model.safetensors"),gpu_seconds=sum(
                             v["scoring_seconds"] for v in profiles.values()),
                         wall_seconds=perf_counter()-start,paid_api_calls=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage",required=True)
    for stage in ("freeze","run"):
        sub = stages.add_parser(stage)
        for field in ("source","review","output")+(("frozen","model") if stage=="run" else ()):
            sub.add_argument("--"+field,type=Path,required=True)
        if stage == "freeze":
            sub.add_argument("--generic-control",action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    {"freeze":freeze,"run":run}[args.stage](args)
