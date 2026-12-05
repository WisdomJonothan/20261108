#!/usr/bin/env python3
"""Strict submission validator for RETECO Track-1a run files.

Wraps the official `scripts/official/format_checker.py` (same rules as the
CodaBench checker) and adds the checks that only bite at submission time:

  * topic-id set is *exactly* the set in `examples_<split>.jsonl`
    (a missing query scores zero officially, an unknown one is discarded)
  * every document id belongs to that domain's `documents.jsonl`
  * ranks are contiguous 1..n, scores are finite and strictly non-increasing
  * no duplicate doc ids within a topic
  * optional --detie OUT: rewrite a de-tied copy (score - 1e-9*rank) so that a
    score-sorting scorer cannot permute tied top-10 slots

Usage:
  python validate_submission.py --runs "runs/fused_1_1_*_dev.trec" --split dev
  python validate_submission.py --runs runs/x_test.trec --split test \
      --examples-pattern data/track1_tempo/{domain}/examples_test.jsonl
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.environ.get("RETEco_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OFFICIAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "official", "format_checker.py")


DOMAINS = ["bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
           "iota", "law", "monero", "politics", "quant", "travel", "workplace"]


def domain_of(run_path, declared_split=None):
    """Resolve the domain from the file name, or refuse.

    An unrecognised name used to fall back to the second-to-last token, which
    silently produced a domain that does not exist: every check then skipped and
    the run was reported clean. That is worse than failing, so an unknown name
    is an error the caller must see.
    """
    base = os.path.basename(run_path)
    if not base.endswith(".trec"):
        raise SystemExit("[validate] %s: not a .trec file" % base)
    stem = base[:-5]
    if stem in DOMAINS and declared_split is not None:
        return stem, declared_split
    split = stem.rsplit("_", 1)[-1]
    if split not in ("dev", "test", "train"):
        raise SystemExit(
            "[validate] %s: cannot tell the split from the file name (expected "
            "_dev/_test/_train)" % base)
    for d in DOMAINS:
        if re.search(r"(?:^|_)" + re.escape(d) + r"(?:_|$)", stem[:-len(split) - 1]):
            return d, split
    raise SystemExit(
        "[validate] %s: cannot resolve a Track 1a domain from the file name; "
        "rename it as <anything>_<domain>_<split>.trec"
        % base)


def read_topics(path):
    ids = set()
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                ids.add(json.loads(ln)["id"])
    return ids


def read_corpus_ids(path):
    ids = set()
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                ids.add(json.loads(ln)["id"])
    return ids


def check_run(path, split, examples_pattern, detie, data_root=None, labels=True, exact_count=None):
    domain, run_split = domain_of(path, split)
    errors, warnings = [], []
    if run_split != split:
        errors.append(f"file split {run_split!r} differs from requested split {split!r}")

    # official checker
    data_dir = os.path.join(data_root or os.path.join(ROOT, "data", "track1_tempo"), domain)
    qrels = os.path.join(data_dir, f"qrels_{split}.txt")
    corpus = os.path.join(data_dir, "documents.jsonl")
    if not os.path.isfile(corpus):
        raise SystemExit(
            "[validate] %s: missing %s, so this run cannot be checked "
            "(refusing to report it as clean)" % (path, corpus))
    cmd = [sys.executable, OFFICIAL, path]
    if labels and os.path.exists(qrels):
        cmd += ["--qrels", qrels]
    elif labels and split != "test":
        warnings.append("no qrels_%s.txt; checked format and corpus only" % split)
    if os.path.exists(corpus):
        cmd += ["--corpus", corpus]
    env = dict(os.environ, PYTHONUTF8="1")
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode != 0:
        errors.append(f"official_checker rc={p.returncode}: {(p.stdout + p.stderr)[:400]}")

    # parse run
    topics = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 6:
                errors.append(f"bad column count: {ln[:80]}")
                continue
            qid, _, docid, rank, score, _tag = parts
            try:
                row = (int(rank), float(score), docid)
            except ValueError:
                errors.append(f"{qid}: malformed rank or score")
                continue
            topics.setdefault(qid, []).append(row)

    examples = examples_pattern.format(domain=domain, split=split)
    if not os.path.exists(examples):
        local_examples = os.path.join(data_dir, f"examples_{split}.jsonl")
        if os.path.exists(local_examples):
            examples = local_examples
    if examples and os.path.exists(examples):
        want = read_topics(examples)
        got = set(topics)
        if got - want:
            errors.append(f"unknown topic ids: {sorted(got - want)[:5]} (+{len(got - want)})")
        if want - got:
            errors.append(f"missing topics ({len(want - got)}): {sorted(want - got)[:5]} "
                          f"-> these score 0 officially")
    else:
        raise SystemExit(
            "[validate] %s: no examples file for domain=%s split=%s; without the "
            "query set a submission cannot be checked for unknown or missing "
            "topics (refusing to report it as clean)" % (path, domain, split))

    if os.path.exists(corpus):
        corpus_ids = read_corpus_ids(corpus)
        bad = {d for _, _, d in (x for v in topics.values() for x in v)} - corpus_ids
        if bad:
            errors.append(f"{len(bad)} doc ids not in corpus, e.g. {sorted(bad)[:3]}")

    tie_topics = 0
    tied_top10 = 0
    for qid, rows in topics.items():
        rows.sort(key=lambda r: r[0])
        if exact_count is not None and len(rows) != exact_count:
            errors.append(f"{qid}: expected exactly {exact_count} rows, found {len(rows)}")
        ranks = [r[0] for r in rows]
        if ranks != list(range(1, len(rows) + 1)):
            errors.append(f"{qid}: ranks not contiguous 1..n")
        docs = [r[2] for r in rows]
        if len(set(docs)) != len(docs):
            errors.append(f"{qid}: duplicate doc ids")
        scores = [r[1] for r in rows]
        if any(s != s or s in (float("inf"), float("-inf")) for s in scores):
            errors.append(f"{qid}: non-finite score")
        if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
            errors.append(f"{qid}: scores increase with rank")
        if len(set(scores)) != len(scores):
            tie_topics += 1
            if len(set(scores[:10])) != len(scores[:10]):
                tied_top10 += 1

    if detie and not errors:
        out = detie.format(domain=domain, split=run_split)
        # Always materialise the output for the current input, ties or not: the
        # eval pipeline scores this file unconditionally, so writing only when
        # ties exist would leave either a missing file or, worse, a stale one
        # from an earlier run that the scorer would then read as this result.
        fixed = {}
        for qid, rows in topics.items():
            prev = None
            out_rows = []
            for rank, score, docid in rows:
                if prev is not None and score >= prev:
                    score = prev - max(1e-9, abs(prev) * 1e-9)
                prev = score
                out_rows.append((rank, score, docid))
            fixed[qid] = out_rows
        tmp = out + ".partial"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            for qid, rows in fixed.items():
                for rank, score, docid in rows:
                    f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score!r}\trrf\n")
        os.replace(tmp, out)
        # re-read the file we just wrote: the scorer reads this exact file, so it
        # is the artefact that has to be strictly ordered, not our in-memory copy
        reparsed = {}
        with open(out, encoding="utf-8") as f:
            for ln in f:
                qid, _q0, docid, rank, score, _tag = ln.split()
                reparsed.setdefault(qid, []).append((int(rank), float(score), docid))
        if set(reparsed) != set(topics):
            errors.append("de-tied file: topic set differs from the source run")
        for qid, rows2 in reparsed.items():
            rows2.sort(key=lambda r: r[0])
            sc = [r[1] for r in rows2]
            if any(s != s for s in sc):
                errors.append("de-tied " + qid + ": non-finite score")
                break
            if any(sc[i] <= sc[i + 1] for i in range(len(sc) - 1)):
                errors.append("de-tied " + qid + ": scores not strictly decreasing")
                break
        warnings.append("deterministic copy written and re-validated: " + out)

    return {"run": os.path.relpath(path, ROOT), "domain": domain, "split": run_split,
            "topics": len(topics), "lines": sum(len(v) for v in topics.values()),
            "topics_with_ties": tie_topics, "topics_with_tied_top10": tied_top10,
            "errors": errors, "warnings": warnings}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="glob(s) or paths")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--examples-pattern", default="data/track1_tempo/{domain}/examples_{split}.jsonl")
    ap.add_argument("--data-root", help="Track 1a directory containing one folder per domain")
    ap.add_argument("--no-qrels", action="store_true", help="Validate using query and corpus IDs only")
    ap.add_argument("--all-domains", action="store_true", help="Require one run for each Track 1a domain")
    ap.add_argument("--exact-count", type=int, help="Require this many results per topic")
    ap.add_argument("--detie", default=None, help="output pattern, e.g. 'runs/detied_{domain}_{split}.trec'")
    ap.add_argument("--json", default="results/submission_validation.json")
    args = ap.parse_args()

    paths = []
    for pat in args.runs:
        paths.extend(sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat])
    if not paths:
        print("no run files matched", file=sys.stderr)
        return 2
    if args.split not in ("train","dev","test"):
        ap.error("--split must be train, dev or test")
    if args.exact_count is not None and args.exact_count<=0:
        ap.error("--exact-count must be positive")
    if args.all_domains:
        domains = [domain_of(p,args.split)[0] for p in paths]
        if len(domains)!=len(DOMAINS) or set(domains)!=set(DOMAINS):
            print("--all-domains requires one file per Track 1a domain",file=sys.stderr)
            return 2
    reports = [check_run(p, args.split, args.examples_pattern, args.detie, args.data_root,
                         not args.no_qrels, args.exact_count) for p in paths]
    n_err = sum(len(r["errors"]) for r in reports)
    for r in reports:
        status = "OK " if not r["errors"] else "FAIL"
        print(f"{status} {r['run']:44s} topics={r['topics']:4d} lines={r['lines']:6d} "
              f"ties={r['topics_with_ties']:3d} tied_top10={r['topics_with_tied_top10']:3d}")
        for e in r["errors"][:3]:
            print("   !", e)
        for w in r["warnings"][:2]:
            print("   ~", w)
    out = os.path.join(ROOT, args.json)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"split": args.split, "files": reports, "total_errors": n_err,
                   "require_all_domains": args.all_domains, "exact_count": args.exact_count,
                   "qrels_enabled": not args.no_qrels}, f, indent=1)
    print(f"\n{len(reports)} files, {n_err} errors -> {out}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
