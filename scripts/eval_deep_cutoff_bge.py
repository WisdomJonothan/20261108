"""Trace deep candidate admissions through a held-out BGE ranker."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from coverage_cf_bound import read_steps
from cross_source_rank_roles import key
from eval_deep_cutoff_exchange import HEAD
from eval_train_deep_candidate_compression import read_ranks
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from score_query_fusion_ce import digest


def z(values):
    values = np.asarray(values, dtype=np.float64)
    spread = values.std()
    return (values - values.mean()) / spread if spread > 1e-12 else np.zeros(len(values))


def rank(docs, logits, dense, use_dense):
    values = z([logits[d] for d in docs]) if use_dense else np.array([logits[d] for d in docs])
    if use_dense:
        values += z([dense[d] for d in docs])
    return [docs[i] for i in np.argsort(-values, kind="stable")]


def indexed(rows):
    table = {key(row): row for row in rows}
    if len(table) != len(rows):
        raise ValueError("A document bank repeats a topic")
    return table


def base(args):
    start = perf_counter()
    source = load(args.source)
    if digest(source["rows"]) != source["sha256"] or len(source["rows"]) != 1211:
        raise ValueError("Use the original 1,211 frozen decisions")
    tables = {}
    folds = {}
    for fold in range(3):
        archive = args.archive / f"native_crossfit_fold{fold}_tuned_scores_20261203.json.gz"
        order = args.archive / f"native_crossfit_fold{fold}_rankings_20261203.json.gz"
        input_rank = args.crossfit / f"fold{fold}" / "held-retrieval.json.gz"
        ce, saved, raw = map(load, (archive, order, input_rank))
        if (digest(ce["rows"]) != ce["row_sha256"] or digest(saved["rows"]) != saved["sha256"]
                or digest(raw["rows"]) != raw["sha256"] or raw["sha256"] != saved["raw_retrieval_sha256"]
                or ce["row_sha256"] != saved["score_hashes"]["tuned"]
                or ce["model_sha256"] != saved["snapshot"]["full_state_sha256"]
                or saved["fold"] != fold or ce["new_cost"].get("inference_dtype", "float16") != "float16"):
            raise ValueError(f"Fold {fold} cached inputs changed")
        folds[fold] = dict(model=ce["model_sha256"], snapshot=ce["crossfit_snapshot"], recipe=ce["recipe"],
                           archive=file_sha(archive), order=file_sha(order), retrieval=file_sha(input_rank))
        tables[fold] = tuple(indexed(p["rows"]) for p in (ce, saved, raw))
    rows = []
    for row in source["rows"]:
        k = key(row)
        fold = row["fold"]
        ce, saved, raw = (table[k] for table in tables[fold])
        docs = raw["docs"]
        if ce["docs"] != docs or saved["dense"] != docs or docs[:HEAD+1] != row["docs"][:HEAD+1]:
            raise ValueError("The raw mxbai shortlist or archived BGE order differs")
        logits = dict(zip(docs, (p["score"] for p in ce["documents"]), strict=True))
        dense = dict(zip(docs, raw["dense"], strict=True))
        for name, use_dense in (("ce", False), ("fusion", True)):
            if rank(docs, logits, dense, use_dense) != saved["ranks"][f"tuned/{name}"]:
                raise ValueError(f"The 100-candidate {name} ranking failed to reconstruct")
        head = docs[:HEAD+1]
        ranks = {f"raw30_{name}": rank(head, logits, dense, use_dense)[:10]
                 for name, use_dense in (("ce", False), ("fusion", True))}
        ranks.update({f"raw100_{name}": saved["ranks"][f"tuned/{name}"][:10]
                      for name in ("ce", "fusion")})
        rows.append({k: row[k] for k in ("domain", "qid", "fold", "component")}
                    | dict(docs=head, logits={d: logits[d] for d in head},
                           dense={d: dense[d] for d in head}, ranks=ranks, query_sha256=ce["query_sha256"],
                           ledger={d: [p["model_inputs"], p["input_tokens"]]
                                   for d, p in zip(docs, ce["documents"], strict=True) if d in head},
                           logical_inputs={
                               str(width): [sum(p[field] for p in ce["documents"][:width])
                                            for field in ("model_inputs", "input_tokens")]
                               for width in (30, 100)}))
    save(args.output, dict(rows=rows, sha256=digest(rows), folds=folds, judges=source["judges"],
                          source_sha256=file_sha(args.source), wall_seconds=perf_counter()-start))


def prepare(args):
    start = perf_counter()
    baseline, selected, gate = map(load, (args.baseline, args.selected, args.gate))
    if (digest(baseline["rows"]) != baseline["sha256"] or digest(selected["rows"]) != selected["sha256"]
            or baseline["source_sha256"] != selected["source_sha256"]
            or gate["predictions_sha256"] != file_sha(args.selected)):
        raise ValueError("Frozen BGE baseline and challenger decisions differ")
    test = gate["paired"]["estimates"]["semantic200_vs_pointwise"]
    if (test["point"] < .004 or test["shared_support_ci95"][0] <= 0 or gate["summary"]["semantic200"]["delta"] <= 0):
        raise SystemExit("The registered candidate-availability criterion was missed; no BGE inference was started.")
    choices = indexed(selected["rows"])
    indexed_baseline = indexed(baseline["rows"])
    grouped = defaultdict(list)
    for row in baseline["rows"]:
        domain, topic = key(row)
        old = choices[domain, topic]
        if not old["choices"]:
            continue
        if old["docs"][:HEAD+1] != row["docs"] or old["fold"] != row["fold"]:
            raise ValueError("A semantic choice belongs to a different fold or raw pool")
        grouped[domain].append(row)
    if sum(map(len, grouped.values())) != 126:
        raise ValueError("The matched experiment requires 126 edited topics")
    public = defaultdict(list)
    for domain, rows in sorted(grouped.items()):
        ranks = read_ranks(args.runs / f"dense_mxbai_{domain}_train.trec", {str(row["qid"]) for row in rows})
        # Reuse the exact question representation from the archived BGE measurement.
        for row in rows:
            d, q = key(row)
            member = choices[d,q]
            slate = ranks[q][:300]
            if [doc for i, _, doc in slate if i <= 30 or i > 100] != member["docs"]:
                raise ValueError("Raw dense scores come from a different rank sequence")
            dense = {doc: value for _, value, doc in slate}
            docs = list(dict.fromkeys([row["docs"][-1], *member["choices"].values()]))
            public[row["fold"]].append(dict(domain=d, qid=q, document_ids=docs, choices=member["choices"],
                                            dense={doc: dense[doc] for doc in docs}))
    hashes = write_inputs(args, indexed_baseline, public)
    save(args.output, dict(panels=public, input_hashes=hashes, sha256=digest(public),
                          baseline_sha256=file_sha(args.baseline), selected_sha256=file_sha(args.selected),
                          gate_sha256=file_sha(args.gate), wall_seconds=perf_counter()-start))


def write_inputs(args, indexed_baseline, public):
    inputs = defaultdict(list)
    for fold, panel in public.items():
        private = load(args.crossfit / f"fold{fold}" / "held-inputs.private.json.gz")
        if digest(private["rows"]) != private["input_sha256"]:
            raise ValueError("Original BGE input bank failed its checksum")
        questions = indexed(private["rows"])
        for row in panel:
            old = questions[key(row)]
            if digest(old["query"]) != indexed_baseline[key(row)]["query_sha256"]:
                raise ValueError("The original BGE question text changed")
            inputs[fold].append({**old, "docs": row["document_ids"]})
    args.work.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for fold, rows in inputs.items():
        path = args.work / f"fold{fold}-inputs.private.json.gz"
        if path.exists():
            raise FileExistsError(path)
        qs = digest([[r["domain"], r["qid"], digest(r["query"])] for r in rows])
        sig = digest(rows)
        save(path, dict(rows=rows, query_sha256=qs, input_sha256=sig))
        hashes[fold] = dict(input_sha256=sig, query_sha256=qs)
    return hashes


def prepare_shortlists(args):
    start = perf_counter()
    baseline, selected, measured = map(load,(args.baseline,args.selected,args.measured))
    if (digest(baseline["rows"]) != baseline["sha256"] or digest(selected["rows"]) != selected["sha256"]
            or baseline["source_sha256"] != selected["source_sha256"]
            or digest(measured["rows"]) != measured["rows_sha256"]
            or selected["measurement_sha256"] != file_sha(args.measured)):
        raise ValueError("The original edit scope and semantic measurements changed")
    originals = indexed(baseline["rows"])
    judged = indexed(measured["rows"])
    mask = {key(r):r for r in selected["rows"] if r["choices"]}
    if len(judged) != 126 or set(judged) != set(mask):
        raise ValueError("Use the same 126 fixed edit topics")
    groups = defaultdict(list)
    for row in baseline["rows"]:
        if key(row) in mask:
            groups[row["domain"]].append(row)
    public = defaultdict(list)
    for domain,rows in sorted(groups.items()):
        full = read_ranks(args.runs/f"dense_mxbai_{domain}_train.trec",{str(r["qid"]) for r in rows})
        for row in rows:
            d,q = key(row)
            member, grades = mask[d,q], judged[d,q]["logits"]
            raw = full[q][:300]
            pool = [doc for i,_,doc in raw if i <= 30 or i > 100]
            if pool != member["docs"] or pool[:30] != row["docs"] or pool[29:] != list(grades):
                raise ValueError("Candidate locations and semantic score order differ")
            incumbent,*deep = grades
            raw_ten = deep[:10]
            semantic_ten = sorted(deep,key=lambda doc:-grades[doc])[:10]
            if semantic_ten[0] != member["choices"]["semantic200"]:
                raise ValueError("The original semantic winner no longer reproduces")
            docs = list(dict.fromkeys([incumbent,*raw_ten,*semantic_ten]))
            dense = {doc: value for _,value,doc in raw if doc in docs}
            public[row["fold"]].append(dict(domain=d,qid=q,document_ids=docs,dense=dense,
                                            shortlists={"raw_deep10":raw_ten,"semantic_deep10":semantic_ten}))
    hashes = write_inputs(args,originals,public)
    save(args.output,dict(panels=public,input_hashes=hashes,sha256=digest(public),
                          baseline_sha256=file_sha(args.baseline),selected_sha256=file_sha(args.selected),
                          measured_sha256=file_sha(args.measured),wall_seconds=perf_counter()-start))


def freeze(args):
    start = perf_counter()
    b, p = map(load, (args.baseline, args.prepared))
    if digest(p["panels"]) != p["sha256"] or p["baseline_sha256"] != file_sha(args.baseline):
        raise ValueError("A frozen BGE input changed")
    base_rows = indexed(b["rows"])
    changes, costs = {}, {}
    shortlist_mode = "measured_sha256" in p
    for fold, rows in p["panels"].items():
        path = args.work / f"fold{fold}-scores.json.gz"
        bank = load(path)
        recipe = b["folds"][fold]
        if (digest(bank["rows"]) != bank["row_sha256"] or bank["recipe"] != recipe["recipe"]
                or bank["model_sha256"] != recipe["model"] or bank["crossfit_snapshot"] != recipe["snapshot"]
                or any(bank[k] != v for k, v in p["input_hashes"][fold].items())):
            raise ValueError(f"Fold {fold} model or inference recipe differs")
        costs[fold] = bank["new_cost"] | {"measurement_sha256": file_sha(path)}
        for row, score in zip(rows, bank["rows"], strict=True):
            docs = row["document_ids"]
            k = key(row)
            if k != key(score) or docs != score["docs"] or score["query_sha256"] != base_rows[k]["query_sha256"]:
                raise ValueError("New CE logits do not line up with the saved topics")
            logits = dict(zip(docs, (r["score"] for r in score["documents"]), strict=True))
            ledger = dict(zip(docs, ([r["model_inputs"], r["input_tokens"]] for r in score["documents"]), strict=True))
            changes[k] = row | dict(logits=logits, ledger=ledger)
    rows = []
    for row in b["rows"]:
        changed = changes.get(key(row))
        record = {k: row[k] for k in ("domain", "qid", "component", "fold")}
        record["ranks"] = row["ranks"].copy()
        if changed:
            head = row["docs"][:HEAD]
            incumbent = row["docs"][-1]
            logits = row["logits"] | changed["logits"]
            dense = row["dense"] | changed["dense"]
            if dense[incumbent] != row["dense"][incumbent] or changed["ledger"][incumbent] != row["ledger"][incumbent]:
                raise ValueError("Rank-30 reference score was measured with different inputs")
            record["bridge_delta"] = logits[incumbent] - row["logits"][incumbent]
            record["bridge_top10_changed"] = (
                rank(row["docs"], logits, dense, True)[:10] != row["ranks"]["raw30_fusion"])
            choices = changed.get("choices",{})
            if shortlist_mode:
                for name, candidates in changed["shortlists"].items():
                    if len(set(candidates)) != 10 or incumbent in candidates:
                        raise ValueError("Each shortlist must have ten distinct outsiders")
                    winner = max(candidates,key=logits.__getitem__)
                    choices[name] = winner
                    choices[name+"_guarded"] = winner if logits[winner] > logits[incumbent] else incumbent
                record["incumbent"] = incumbent
                record["nominees"] = choices
                nominee = choices["semantic_deep10"]
                record["admission_priority"] = dict(margin=logits[nominee]-logits[incumbent],
                                                     absolute=logits[nominee])
            for arm, doc in choices.items():
                docs = [*head, doc]
                ledger = row["ledger"] | changed["ledger"]
                record.setdefault("replacement_inputs", {})[arm] = [
                    sum(ledger[d][i] for d in docs) for i in range(2)]
                for method in ("ce","fusion"):
                    record["ranks"][arm+"_"+method] = (
                        row["ranks"]["raw30_"+method] if doc == incumbent else rank(
                            docs,logits,dense,method=="fusion")[:10])
                if arm == "semantic200":
                    slot = dense | {doc: dense[incumbent]}
                    record["ranks"][arm+"_slot_fusion"] = rank(docs, logits, slot, True)[:10]
        example = p["panels"][str(row["fold"])][0]
        arms = (tuple(k+suffix for k in example["shortlists"] for suffix in ("","_guarded"))
                if shortlist_mode else tuple(example["choices"]))
        for arm in arms:
            for method in ("ce", "fusion"):
                record["ranks"].setdefault(arm+"_"+method, row["ranks"]["raw30_"+method])
        if not shortlist_mode:
            record["ranks"].setdefault("semantic200_slot_fusion", row["ranks"]["raw30_fusion"])
        record["logical_inputs"] = row["logical_inputs"]
        rows.append(record)
    if shortlist_mode:
        half_budget_orders(rows)
    save(args.output, dict(rows=rows, sha256=digest(rows), judges=b["judges"],
                          baseline_sha256=file_sha(args.baseline), prepared_sha256=file_sha(args.prepared),
                          physical_cost=costs, wall_seconds=perf_counter()-start))


def half_budget_orders(rows):
    by_domain = defaultdict(list)
    for row in rows:
        if row.get("admission_priority",{}).get("margin",0.) > 0:
            by_domain[row["domain"]].append(row)
    for priority in ("margin","absolute"):
        chosen = {
            key(row)
            for entries in by_domain.values()
            for row in sorted(entries,key=lambda r: (-r["admission_priority"][priority],str(r["qid"])))
            [:(len(entries)+1)//2]
        }
        name = "semantic_half_"+priority
        for row in rows:
            active = key(row) in chosen
            row["ranks"][name+"_fusion"] = row["ranks"]["semantic_deep10_fusion" if active else "raw30_fusion"]
            if "nominees" in row:
                row["nominees"][name] = row["nominees"]["semantic_deep10"] if active else row["incumbent"]
                row["replacement_inputs"][name] = (row["replacement_inputs"]["semantic_deep10"] if active
                                                    else row["logical_inputs"]["30"])


def score(args, expected_topics=1211, references=None, extra_contrasts=()):
    from pytrec_eval import RelevanceEvaluator

    start = perf_counter()
    packet = load(args.predictions)
    rows = packet["rows"]
    if len(rows) != expected_topics or digest(rows) != packet["sha256"]:
        raise ValueError("Frozen decisions changed")
    arms = tuple(rows[0]["ranks"])
    if references is None:
        references = {arm: "raw30_ce" if arm.endswith("_ce") else "raw30_fusion" for arm in arms}
    paths = {d: args.data / d / "qrels_train.txt" for d in packet["judges"]}
    if {d: file_sha(p) for d, p in paths.items()} != packet["judges"]:
        raise ValueError("Official TRAIN judgments changed")
    judgments = {d: load_qrels(p) for d,p in paths.items()}
    steps = {d: read_steps(p.with_name("qrels_steps_train.txt")) for d,p in paths.items()}
    scored, groups = [], defaultdict(list)
    for row in rows:
        d, q = key(row)
        gold = judgments[d][q]
        marks = steps[d].get(q, {})
        ranks = row["ranks"]
        if set(ranks) != set(arms) or any(len(set(rank)) != 10 for rank in ranks.values()):
            raise ValueError("Every arm needs an ordered top ten for the same full roster")
        grades = {arm: ndcg_at_k(r, gold) for arm,r in ranks.items()}
        coverage = {arm: sum(bool(set(r) & g) for g in marks.values()) for arm,r in ranks.items()}
        changes = {arm: movements(ranks[references[arm]], r, gold) for arm, r in ranks.items()}
        for arm, change in changes.items():
            components = sum(change[k] for k in ("admission_ndcg", "departure_ndcg", "retained_ndcg"))
            reference = grades[references[arm]]
            if abs(grades[arm] - reference - components) > 1e-12:
                raise ValueError("Evidence flow does not add up to the change in nDCG")
        groups[d].append(len(scored))
        scored.append(dict(domain=d, qid=q, component=row["component"], ndcg=grades,
                           steps=coverage, total_steps=len(marks), changes=changes))
    contrasts = [(arm, references[arm]) for arm in arms if arm != references[arm]]
    contrasts += [(arm, "raw100_fusion") for arm in arms if arm.startswith("pool100_dense")]
    if "semantic200_fusion" in arms:
        contrasts.extend([("semantic200_fusion", "pointwise_fusion"),
                          ("semantic200_slot_fusion", "semantic200_fusion")])
    if "semantic_deep10_fusion" in arms:
        contrasts.extend([(f"semantic_deep10{suffix}_fusion",f"raw_deep10{suffix}_fusion")
                          for suffix in ("","_guarded")])
    if "semantic_half_margin_fusion" in arms:
        contrasts.append(("semantic_half_margin_fusion","semantic_half_absolute_fusion"))
    if "semantic_deep10_forced" in arms:
        contrasts.extend((f"semantic_deep10_{policy}", f"raw_deep10_{policy}")
                         for policy in ("forced", "guarded"))
        contrasts.extend((f"{source}_{policy}", f"{source}_ordinary")
                         for source in ("raw_deep10", "semantic_deep10") for policy in ("forced", "guarded"))
    contrasts.extend(extra_contrasts)
    values = np.array([[r["ndcg"][a]-r["ndcg"][b] for a,b in contrasts] for r in scored])
    inference = paired_intervals(scored, [np.array(i) for i in groups.values()], values, list(groups),
                                 [f"{a}_vs_{b}" for a,b in contrasts], [r["component"] for r in scored])
    macros = {arm: mean(mean(scored[i]["ndcg"][arm] for i in indices) for indices in groups.values())
              for arm in arms}
    domain_results = {}
    verified = 0
    for d, indices in groups.items():
        gold = {str(rows[i]["qid"]): dict.fromkeys(judgments[d][str(rows[i]["qid"])], 1)
                or {"__no_judgments__": 0} for i in indices}
        scorer = RelevanceEvaluator(gold, {"ndcg_cut.10"})
        domain_results[d] = {}
        for arm in arms:
            run = {str(rows[i]["qid"]): {doc: 10-rank for rank, doc in enumerate(rows[i]["ranks"][arm])}
                   for i in indices}
            scores = scorer.evaluate(run)
            if set(scores) != set(run) or any(abs(scores[str(scored[i]["qid"])]["ndcg_cut_10"]
                                               - scored[i]["ndcg"][arm]) > 1e-12 for i in indices):
                raise ValueError("The independent nDCG scorer disagrees")
            verified += len(indices)
            annotated = [i for i in indices if scored[i]["total_steps"]]
            domain_results[d][arm] = dict(
                ndcg=mean(scored[i]["ndcg"][arm] for i in indices),
                step_coverage=mean(scored[i]["steps"][arm]/scored[i]["total_steps"] for i in annotated)
                if annotated else None,
                changes={key:sum(scored[i]["changes"][arm][key] for i in indices)
                         for key in scored[indices[0]]["changes"][arm]},
            )
    bridge = [r for r in rows if "bridge_delta" in r]
    candidate_outcomes = {}
    shortlist_rows = [r for r in rows if "nominees" in r]
    if shortlist_rows:
        for arm in shortlist_rows[0]["nominees"]:
            counts = dict(changes=0, positive_added=0, positive_removed=0)
            for r in shortlist_rows:
                d,q = key(r)
                old, new = r["incumbent"], r["nominees"][arm]
                if old != new:
                    counts["changes"] += 1
                    counts["positive_added"] += new in judgments[d][q]
                    counts["positive_removed"] += old in judgments[d][q]
            candidate_outcomes[arm] = counts
    widths = ("30", "100")
    input_totals = {
        width: [sum(r["logical_inputs"][width][i] for r in rows) for i in range(2)]
        for width in widths
    }
    if bridge:
        for arm in bridge[0]["replacement_inputs"]:
            input_totals[arm] = [
                sum(r.get("replacement_inputs", {}).get(arm, r["logical_inputs"]["30"])[i] for r in rows)
                for i in range(2)
            ]
    save(args.output, dict(rows=scored, macros=macros, per_domain=domain_results,
                          independently_verified=verified, paired=inference,
                          bridge=dict(questions=len(bridge), maximum_logit_shift=max(
                              (abs(r["bridge_delta"]) for r in bridge), default=0.0),
                              changed_top10=sum(r["bridge_top10_changed"] for r in bridge)),
                          predictions_sha256=file_sha(args.predictions),
                          logical_inputs=dict(fields=["model_inputs", "input_tokens"], totals=input_totals),
                          candidate_outcomes=candidate_outcomes,
                          physical_cost=packet.get("physical_cost", {}), wall_seconds=perf_counter()-start))
    print(macros)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    parsers = cli.add_subparsers(dest="stage", required=True)
    stages = {"base": ("archive", "crossfit", "source"),
              "prepare": ("baseline", "selected", "gate", "crossfit", "runs", "work"),
              "prepare-shortlists": ("baseline", "selected", "measured", "crossfit", "runs", "work"),
              "freeze": ("baseline", "prepared", "work"),
              "score": ("data", "predictions")}
    for stage, required in stages.items():
        parser = parsers.add_parser(stage)
        for field in (*required, "output"):
            parser.add_argument("--"+field, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    {"base": base, "prepare": prepare, "prepare-shortlists": prepare_shortlists,
     "freeze": freeze, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
