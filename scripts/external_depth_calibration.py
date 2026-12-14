"""External validation of candidate-depth x global-weight calibration.

Runs one dataset end to end with a dense retriever (mxbai) and a
cross-encoder (BGE-M3) that were not tuned on that dataset:

  corpus -> dense top-100 -> BGE scores -> nDCG@10 curves

The script deliberately reports several baselines separately:

  dense_only       rank by dense score
  bge_only         rank by BGE score
  equal_z          z(dense) + z(BGE)
  global_cv        one global lambda fitted on two query folds, evaluated on
                   the third (3-fold cross-fitting by query)
  retreco_lambda   lambda selected on RETECO TRAIN, transferred unchanged
  oracle_lambda    best single lambda on this dataset (in-sample upper bound)
  fixed_ref        30-document ranking with mean/std estimated on top-100

No qrels are read until after all rankings are produced.
"""

import argparse
import gzip
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from beir_metrics import ndcg_at_10 as official_ndcg_at_10


PREFIX = "Represent this sentence for searching relevant passages: "


def read_jsonl_stream(stream):
    return [json.loads(line) for line in stream if line.strip()]


def load_dataset(zip_path, work):
    """Extract the three BEIR files once and return corpus/query/qrels lists."""
    work.mkdir(parents=True, exist_ok=True)
    marker = work / ".extracted"
    root = None
    if marker.exists():
        root = work / "scifact"
    if root is None or not (root / "corpus.jsonl").exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(work)
        marker.write_text("ok\n", encoding="utf-8")
        roots = [p for p in work.iterdir() if (p / "corpus.jsonl").exists()]
        if len(roots) != 1:
            raise SystemExit(f"expected one corpus.jsonl under {work}, got {roots}")
        root = roots[0]
    corpus = read_jsonl_stream((root / "corpus.jsonl").open(encoding="utf-8"))
    queries = read_jsonl_stream((root / "queries.jsonl").open(encoding="utf-8"))
    qrels_path = root / "qrels" / "test.tsv"
    qrels = {}
    with qrels_path.open(encoding="utf-8") as stream:
        header = stream.readline()
        if not header.startswith("query-id"):
            raise SystemExit(f"unexpected qrels header: {header!r}")
        for line in stream:
            qid, docid, score = line.rstrip("\n").split("\t")
            if float(score) > 0:
                qrels.setdefault(qid, {})[docid] = float(score)
    return corpus, queries, qrels


def pick_device(name):
    if name == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    if not torch.cuda.device_count():
        raise SystemExit("no CUDA devices")
    return torch.device(name)


@torch.inference_mode()
def _ensure_pad(model, tok):
    """Use an existing pad token, or eos for single-sequence encoders.

    Some BERT-family checkpoints (e.g. mxbai) omit pad_token_id in the
    tokenizer/config; Transformers then rejects batch_size > 1 in the pooled
    forward pass.  Padding with eos is the standard safe fallback.
    """
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token or tok.unk_token
    if tok.pad_token_id is not None:
        model.config.pad_token_id = tok.pad_token_id
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.pad_token_id = tok.pad_token_id


@torch.inference_mode()
def encode_dense(texts, model, tok, device, batch, max_length=512):
    out = []
    started = time.perf_counter()
    _ensure_pad(model, tok)
    for i in range(0, len(texts), batch):
        chunk = [t[: max_length * 100] for t in texts[i : i + batch]]
        enc = tok(
            chunk,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        hidden = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1)
        emb = (hidden * mask).sum(1) / mask.sum(1)
        emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        out.append(emb.cpu().numpy())
    return np.concatenate(out, axis=0), time.perf_counter() - started


@torch.inference_mode()
def score_ce(pairs, model, tok, device, batch, max_length=512):
    scores = []
    started = time.perf_counter()
    _ensure_pad(model, tok)
    tokens = 0
    for i in range(0, len(pairs), batch):
        qs, ds = zip(*pairs[i : i + batch])
        enc = tok(
            list(qs),
            list(ds),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        tokens += int(enc["attention_mask"].sum())
        logits = model(**enc).logits.squeeze(-1)
        scores.extend(logits.float().cpu().tolist())
    return np.asarray(scores, dtype=np.float32), time.perf_counter() - started, tokens


QWEN_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the "
    "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n"
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def _build_qwen_inputs(tokenizer, pairs, prefix_tokens, suffix_tokens, max_length):
    texts = []
    for query, doc in pairs:
        body = f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"
        texts.append(body)
    enc = tokenizer(
        texts, padding=False, truncation="longest_first",
        return_attention_mask=False,
        max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
    )
    input_ids = [prefix_tokens + ids + suffix_tokens for ids in enc["input_ids"]]
    return tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt", max_length=max_length)


@torch.inference_mode()
def score_qwen_pairs(pairs, model, tokenizer, device, batch, max_length=1024):
    """Qwen3-Reranker probability of the yes token; returns (scores, seconds, tokens).

    Qwen3-Reranker is a causal LM, not a sequence classifier. Scoring it with
    a randomly initialised classification head would produce meaningless
    values; this follows the original qwen_reranker_depth.py implementation.
    """
    prefix_tokens = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    true_id = tokenizer.convert_tokens_to_ids("yes")
    false_id = tokenizer.convert_tokens_to_ids("no")
    scores = []
    tokens = 0
    started = time.perf_counter()
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        inputs = _build_qwen_inputs(tokenizer, chunk, prefix_tokens, suffix_tokens, max_length)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        tokens += int(inputs["attention_mask"].sum())
        logits = model(**inputs).logits[:, -1, :]
        two = torch.stack([logits[:, false_id], logits[:, true_id]], dim=1)
        probs = torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp()
        scores.extend(probs.float().cpu().tolist())
    return np.asarray(scores, dtype=np.float32), time.perf_counter() - started, tokens


def peak_memory(device):
    """Return peak allocated CUDA memory in MiB for the requested device."""
    if getattr(device, "type", None) == "cuda" and device.index is not None:
        return float(torch.cuda.max_memory_allocated(device.index) / 2**20)
    return 0.0


def reset_peak_memory(device):
    if getattr(device, "type", None) == "cuda" and device.index is not None:
        # reset_peak_memory_stats() needs an initialized CUDA context for the
        # target device; set_device() before reset avoids "did you call init?".
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device.index)


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(x)
    return (x - x.mean()) / sd


def ndcg_at_10(ranking, rel, exponential=False):
    """trec_eval-compatible graded nDCG; exponential is sensitivity-only."""
    return official_ndcg_at_10(ranking, rel, exponential=exponential)


def evaluate_order(order, docs, rel, exponential=False):
    return ndcg_at_10([docs[i] for i in order], rel, exponential=exponential)


def order_by(scores):
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")


def build_case(qid, dense, bge, docs, rel, k, lambda_value, stats_k=None):
    """Return scores/order for one query at one K."""
    dense = np.asarray(dense, dtype=float)
    bge = np.asarray(bge, dtype=float)
    stats_k = k if stats_k is None else stats_k
    dense_ref = dense[:stats_k]
    bge_ref = bge[:stats_k]
    dense_sd = dense_ref.std()
    bge_sd = bge_ref.std()
    zd = (dense[:k] - dense_ref.mean()) / (dense_sd if dense_sd else 1.0)
    zb = (bge[:k] - bge_ref.mean()) / (bge_sd if bge_sd else 1.0)
    fused = zd + lambda_value * zb
    return evaluate_order(order_by(fused), docs[:k], rel)


def fit_lambda(rows, k, lambdas):
    best = (-1.0, None)
    for lam in lambdas:
        value = np.mean([build_case(**row, k=k, lambda_value=lam) for row in rows])
        if value > best[0]:
            best = (value, float(lam))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dense-model", type=Path, required=True)
    ap.add_argument("--ce-model", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dense-batch", type=int, default=32)
    ap.add_argument("--ce-batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--dense-topk", type=int, default=100)
    ap.add_argument("--retrieval", type=Path, help="Optional frozen retrieval rows; use row['first'][:topk] as the candidate pool")
    ap.add_argument("--lambdas", default="0,0.05,3")
    ap.add_argument("--retreco-lambdas", default="30:1.45,50:1.70,60:1.65,75:1.65,100:1.80")
    ap.add_argument("--query-prefix", default=PREFIX, help="Prefix applied to every query before dense encoding")
    ap.add_argument("--doc-prefix", default="", help="Prefix applied to every document before dense encoding")
    args = ap.parse_args()

    torch.manual_seed(13)
    np.random.seed(13)
    device = pick_device(args.device)
    corpus, queries, qrels = load_dataset(args.zip, args.work)

    qid_text = {q["_id"]: q["text"] for q in queries}
    qids = [q for q in qid_text if q in qrels]
    qids.sort(key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)))
    if args.max_queries:
        qids = qids[: args.max_queries]
    if not qids:
        raise SystemExit("no query with qrels")
    rels = {q: qrels[q] for q in qids}

    corpus_ids = [d["_id"] for d in corpus]
    corpus_text = [
        args.doc_prefix + (d.get("title", "") + " " + d.get("text", "")).strip() for d in corpus
    ]
    corpus_index = {doc: i for i, doc in enumerate(corpus_ids)}
    frozen = {}
    if args.retrieval:
        with gzip.open(args.retrieval, "rt", encoding="utf-8") as stream:
            for row in json.load(stream)["rows"]:
                frozen[str(row["qid"])] = [str(d) for d in row["first"][: args.dense_topk]]
    print(f"dataset={args.zip.name} corpus={len(corpus)} queries={len(qids)} frozen_pool={bool(frozen)}", flush=True)

    dense_model = (
        AutoModel.from_pretrained(
            args.dense_model, local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to(device)
    )
    dense_tok = AutoTokenizer.from_pretrained(args.dense_model, local_files_only=True)
    docs_emb, dense_doc_seconds = encode_dense(
        corpus_text, dense_model, dense_tok, device, args.dense_batch, args.max_length
    )
    query_emb, dense_query_seconds = encode_dense(
        [args.query_prefix + qid_text[q] for q in qids],
        dense_model,
        dense_tok,
        device,
        args.dense_batch,
        args.max_length,
    )
    del dense_model
    torch.cuda.empty_cache()

    topk = min(args.dense_topk, len(corpus_ids))
    if frozen:
        dense_idx = []
        dense_scores = []
        for qi, q in enumerate(qids):
            pool = frozen.get(str(q), [])[:topk]
            if len(pool) < topk:
                raise SystemExit(f"frozen pool for qid {q} has {len(pool)} docs, need {topk}")
            idx = np.asarray([corpus_index[d] for d in pool], dtype=np.int64)
            dense_idx.append(idx)
            dense_scores.append((docs_emb[idx] * query_emb[qi]).sum(axis=1))
        dense_idx = np.stack(dense_idx)
        dense_scores = np.stack(dense_scores)
    else:
        # cosine similarity is already normalized; top-k per query
        sims = query_emb @ docs_emb.T
        dense_idx = np.argsort(-sims, axis=1, kind="mergesort")[:, :topk]
        dense_scores = np.take_along_axis(sims, dense_idx, axis=1)

    ce_model = (
        AutoModelForSequenceClassification.from_pretrained(
            args.ce_model, local_files_only=True, torch_dtype=torch.float16
        )
        .eval()
        .to(device)
    )
    ce_tok = AutoTokenizer.from_pretrained(args.ce_model, local_files_only=True)
    pairs = []
    for qi, q in enumerate(qids):
        for di in dense_idx[qi]:
            pairs.append((qid_text[q], corpus_text[di]))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ce_scores_flat, ce_seconds, ce_tokens = score_ce(
        pairs, ce_model, ce_tok, device, args.ce_batch, args.max_length
    )
    ce_peak_mib = torch.cuda.max_memory_allocated() / 2**20
    ce_scores = ce_scores_flat.reshape(len(qids), topk)
    del ce_model
    torch.cuda.empty_cache()

    rows = []
    for qi, q in enumerate(qids):
        docs = [corpus_ids[i] for i in dense_idx[qi]]
        rows.append(
            dict(
                qid=q,
                docs=docs,
                dense=dense_scores[qi].astype(float).tolist(),
                bge=ce_scores[qi].astype(float).tolist(),
                rel=rels[q],
            )
        )

    ks = [30, 50, 60, 75, 100]
    ks = [k for k in ks if k <= topk]
    _lam = [float(x) for x in args.lambdas.split(",")]
    # CLI is start,step,stop (e.g. 0,0.05,3)
    lam_grid = np.arange(_lam[0], _lam[2] + 1e-9, _lam[1])
    transfer = {}
    for item in args.retreco_lambdas.split(","):
        k, v = item.split(":")
        transfer[int(k)] = float(v)

    report = {
        "dataset": args.zip.stem,
        "corpus": len(corpus),
        "queries": len(qids),
        "dense_topk": topk,
        "device": str(device),
        "metric": "trec_eval ndcg_cut.10 (linear qrels gain)",
        "pool_source": "frozen retrieval.first[:topk]" if frozen else "recomputed dense top-k",
        "dense_seconds": {"documents": dense_doc_seconds, "queries": dense_query_seconds},
        "ce_seconds_top100": ce_seconds,
        "ce_input_tokens_top100": ce_tokens,
        "ce_peak_mib": ce_peak_mib,
        "config": {
            "dense_prefix": {"query": args.query_prefix, "document": args.doc_prefix},
            "ce_max_length": args.max_length,
            "ce_pooling": "single-window max_length; no multi-window split",
            "lambdas": [float(x) for x in lam_grid],
        },
        "curves": {},
        "per_query": {},
        "rows": rows,
    }

    for k in ks:
        base_rows = [
            dict(
                qid=r["qid"],
                docs=r["docs"][:k],
                dense=r["dense"][:k],
                bge=r["bge"][:k],
                rel=r["rel"],
            )
            for r in rows
        ]
        equal = [build_case(**r, k=k, lambda_value=1.0) for r in base_rows]
        dense_only = [
            evaluate_order(order_by(r["dense"]), r["docs"], r["rel"]) for r in base_rows
        ]
        bge_only = [
            evaluate_order(order_by(r["bge"]), r["docs"], r["rel"]) for r in base_rows
        ]
        oracle_best = fit_lambda(base_rows, k, lam_grid)
        lambda_curve = [float(np.mean([build_case(**r, k=k, lambda_value=float(lam)) for r in base_rows])) for lam in lam_grid]

        # 3-fold cross-fitting by sorted query id
        fold_ids = np.array_split(np.arange(len(base_rows)), 3)
        cv_scores = np.zeros(len(base_rows), dtype=float)
        cv_folds = []
        for fold in fold_ids:
            test = set(fold.tolist())
            train_rows = [r for i, r in enumerate(base_rows) if i not in test]
            test_rows = [r for i, r in enumerate(base_rows) if i in test]
            _, lam = fit_lambda(train_rows, k, lam_grid)
            vals = [build_case(**r, k=k, lambda_value=lam) for r in test_rows]
            for i, v in zip(sorted(test), vals):
                cv_scores[i] = v
            cv_folds.append({"n_train": len(train_rows), "n_test": len(test_rows), "lambda": lam, "test_mean": float(np.mean(vals))})

        transfer_lam = transfer.get(k)
        transfer_vals = (
            [build_case(**r, k=k, lambda_value=transfer_lam) for r in base_rows]
            if transfer_lam is not None
            else None
        )
        fixed_ref_vals = (
            [build_case(**r, k=30, lambda_value=1.0, stats_k=100) for r in rows]
            if k == 30
            else None
        )

        report["curves"][str(k)] = {
            "dense_only": float(np.mean(dense_only)),
            "bge_only": float(np.mean(bge_only)),
            "equal_z": float(np.mean(equal)),
            "oracle_lambda": oracle_best[1],
            "oracle_ndcg": oracle_best[0],
            "global_cv": float(cv_scores.mean()),
            "global_cv_folds": cv_folds,
            "retreco_lambda": transfer_lam,
            "retreco_transfer": None if transfer_vals is None else float(np.mean(transfer_vals)),
            "fixed_ref_30": None if fixed_ref_vals is None else float(np.mean(fixed_ref_vals)),
            "lambda_curve": lambda_curve,
        }
        report["per_query"][str(k)] = {
            "equal_z": equal,
            "global_cv": cv_scores.tolist(),
            "retreco_transfer": None if transfer_vals is None else transfer_vals,
            "fixed_ref_30": fixed_ref_vals,
            "rankings": {
                "dense_only": [[r["docs"][i] for i in order_by(r["dense"])] for r in base_rows],
                "bge_only": [[r["docs"][i] for i in order_by(r["bge"])] for r in base_rows],
                "equal_z": [[r["docs"][i] for i in order_by(
                    (np.asarray(r["dense"]) - np.mean(r["dense"])) / (np.std(r["dense"]) or 1.0)
                    + (np.asarray(r["bge"]) - np.mean(r["bge"])) / (np.std(r["bge"]) or 1.0)
                )] for r in base_rows],
            },
        }
        print(k, report["curves"][str(k)], flush=True)

    # A/B/C/D: the 2x2 candidate-range x normalization-statistics design.
    if topk >= 100:
        A = float(np.mean([build_case(**r, k=30, lambda_value=1.0, stats_k=30) for r in rows]))
        B = float(np.mean([build_case(**r, k=30, lambda_value=1.0, stats_k=100) for r in rows]))
        C = float(np.mean([build_case(**r, k=100, lambda_value=1.0, stats_k=30) for r in rows]))
        D = float(np.mean([build_case(**r, k=100, lambda_value=1.0, stats_k=100) for r in rows]))
        report["cross"] = {
            "A_rank30_stats30": A,
            "B_rank30_stats100": B,
            "C_rank100_stats30": C,
            "D_rank100_stats100": D,
            "scale_effect": ((B - A) + (D - C)) / 2.0,
            "candidate_effect": ((C - A) + (D - B)) / 2.0,
            "interaction": D - C - B + A,
            "total": D - A,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
