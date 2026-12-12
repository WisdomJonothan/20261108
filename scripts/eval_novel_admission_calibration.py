"""Compare boundary-conditioned exchange calibration with ordinary relevance scoring."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save
from cross_source_rank_roles import bright, bright_labels, key, native
from eval_novel_displacement import DISCOUNT, TAIL, design, features, fit, labels
from eval_source_rank_fusion import RRF_K
from ir_metrics import ndcg_at_k
from score_query_fusion_ce import digest


READERS = ("pointwise", "symmetric", "role_specific", "rrf")
ARMS = tuple(f"{mode}_{reader}" for mode in ("fixed", "allocated") for reader in READERS)
CONTRASTS = tuple((f"{mode}_role_specific", f"{mode}_{ref}" if ref != "base" else "base")
                  for mode in ("fixed", "allocated") for ref in ("pointwise", "symmetric", "rrf", "base"))


def enumerate_actions(row):
    return [(slot, doc) for slot in TAIL for doc in sorted(row["novel"])]


def pair_features(row, actions, values):
    entrant = np.asarray([values[doc] for _, doc in actions])
    incumbent = np.asarray([values[row["base"][slot]] for slot, _ in actions])
    return entrant - incumbent, np.concatenate((entrant, incumbent), axis=1)


def learn_exchange_models(rows, judgments):
    domain_counts = Counter(r["domain"] for r in rows if r["novel"])
    left, right, outcomes, weights = [], [], [], []
    for row in rows:
        moves = enumerate_actions(row)
        if not moves:
            continue
        domain, qid = key(row)
        gold = judgments[domain][qid]
        idcg = sum(1 / np.log2(i + 2) for i in range(min(10, len(gold)))) or 1.
        values = dict(zip(row["docs"], design(row), strict=True))
        symmetric, roles = pair_features(row, moves, values)
        left.append(symmetric)
        right.append(roles)
        outcomes.extend(int(doc in gold) - int(row["base"][slot] in gold) for slot, doc in moves)
        weights.extend(DISCOUNT[slot] / (domain_counts[domain] * len(moves) * idcg) for slot, _ in moves)
    if set(outcomes) != {-1, 0, 1}:
        raise ValueError("The discovery set needs all three signed outcomes")
    weights = np.asarray(weights) / mean(weights)
    models, report = {}, {}
    with threadpool_limits(2):
        for arm, blocks in (("symmetric", left), ("role_specific", right)):
            x = np.concatenate(blocks)
            scaler = StandardScaler().fit(x, sample_weight=weights)
            model = LogisticRegression(C=.1, max_iter=500).fit(scaler.transform(x), outcomes, sample_weight=weights)
            models[arm] = scaler, model
            report[arm] = dict(center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                               intercept=model.intercept_.tolist(), coefficients=model.coef_.tolist())
    return models, dict(outcomes=dict(Counter(outcomes)), parameters=report)


def estimated_gains(row, moves, pointwise, paired):
    x = design(row)
    values = dict(zip(row["docs"], x, strict=True))
    relevance = dict(zip(row["docs"], pointwise.predict_proba(x)[:, 1], strict=True))
    votes = {doc: 1 / (RRF_K + i) + 1 / (RRF_K + j)
             for i, (doc, j) in enumerate(zip(row["docs"], row["retrieval"], strict=True), 1)}
    symmetric, roles = pair_features(row, moves, values)
    margins = {a: [bank[doc] - bank[row["base"][slot]] for slot, doc in moves]
               for a, bank in (("pointwise", relevance), ("rrf", votes))}
    for a, f in (("symmetric", symmetric), ("role_specific", roles)):
        scaler, model = paired[a]
        margins[a] = model.predict_proba(scaler.transform(f)) @ model.classes_
    discounts = np.asarray([DISCOUNT[slot] for slot, _ in moves])
    return {arm: np.asarray(margins[arm]) * discounts for arm in READERS}


def take_best(moves, scores, allowed):
    i = min(allowed, key=lambda j: (-float(scores[j]), -moves[j][0], moves[j][1]))
    return moves[i], float(scores[i])


def predict(rows, reference, pointwise, paired):
    original = {key(r): r for r in reference["rows"]}
    if len(original) != len(rows) or digest(reference["rows"]) != reference["rows_sha256"]:
        raise ValueError("The archived edited-query roster changed")
    output, groups = [], defaultdict(list)
    with threadpool_limits(2):
        for index, row in enumerate(rows):
            match = original[key(row)]
            if match["base"] != row["base"] or match["novel"] != row["novel"]:
                raise ValueError("The fixed newcomer and incumbent roster changed")
            ref = match["edits"]["calibrated"]
            moves = enumerate_actions(row)
            edits = dict.fromkeys(ARMS)
            maxima = {}
            if moves:
                gains = estimated_gains(row, moves, pointwise, paired)
                for arm, scores in gains.items():
                    maxima[arm] = take_best(moves, scores, range(len(moves)))
                    if ref is not None:
                        same_slot = [i for i, (slot, _) in enumerate(moves) if slot == ref[0]]
                        edits[f"fixed_{arm}"] = take_best(moves, scores, same_slot)[0]
                if ref is not None and tuple(ref) != edits["fixed_pointwise"]:
                    raise ValueError("The original pointwise nominee changed on its archived victim")
            output.append({k: v for k, v in row.items() if k != "retrieval"} | dict(edits=edits, fixed_slot=ref[0] if ref else None))
            groups[row["domain"]].append((index, maxima))
    for group in groups.values():
        quota = sum(output[i]["fixed_slot"] is not None for i, _ in group)
        for arm in READERS:
            candidates = [(i, proposals[arm]) for i, proposals in group if proposals]
            selected = sorted(candidates, key=lambda p: (-p[1][1], output[p[0]]["qid"]))[:quota]
            if len(selected) != quota:
                raise ValueError("The allocated policy cannot spend the archived domain quota")
            for i, (move, _) in selected:
                output[i]["edits"][f"allocated_{arm}"] = move
    return output


def freeze(args):
    start = perf_counter()
    native_args = argparse.Namespace(work=args.native_work)
    discovery = native(native_args, load(args.discovery), features)
    heldout = native(native_args, load(args.heldout), features)
    if (len(discovery) != 183 or len(heldout) != 1022 or {key(r) for r in discovery} & {key(r) for r in heldout}
        or {r["component"] for r in discovery} & {r["component"] for r in heldout}):
        raise ValueError("The discovery and held-out native support components overlap")
    judgments = labels(discovery, args.native_data)
    pointwise, positive = fit(discovery, judgments)
    paired, training = learn_exchange_models(discovery, judgments)
    training.update(questions=len(discovery), pointwise_positives=positive,
                    pointwise_coefficients=pointwise.coef_.tolist(), pointwise_intercept=pointwise.intercept_.tolist(),
                    native_loading_and_fit_seconds=perf_counter() - start)
    independent = bright(argparse.Namespace(work=args.bright_work), load(args.bright), features)
    datasets = (("reteco", heldout, args.native_reference), ("bright", independent, args.bright_reference))
    out = {}
    for name, rows, reference in datasets:
        tick = perf_counter()
        previous = load(reference)
        if (previous["dataset"] != name or previous["lineage"]["heldout" if name == "reteco" else "bright"]
            != file_sha(args.heldout if name == "reteco" else args.bright)):
            raise ValueError("The decision archive points to a different score bank")
        decisions = predict(rows, previous, pointwise, paired)
        out[name] = dict(rows=decisions, rows_sha256=digest(decisions), reference_sha256=file_sha(reference),
                         decision_seconds=perf_counter() - tick)
        print(name, "frozen", len(decisions), "queries", flush=True)
    save(args.output, dict(datasets=out, fit=training, freeze_seconds=perf_counter() - start,
                          lineage={k: file_sha(getattr(args, k)) for k in ("discovery", "heldout", "bright")}))


def grade(row, gold):
    base = row["base"]
    before = ndcg_at_k(base, gold)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(10, len(gold)))) or 1.
    gains, evidence = {"base": 0.}, {}
    for arm, change in row["edits"].items():
        admitted, removed, discount = 0, 0, 0.
        if change is not None:
            slot, doc = change
            if (slot not in TAIL or doc not in row["novel"] or doc in base
                or (arm.startswith("fixed_") and slot != row["fixed_slot"])):
                raise ValueError("The policy violated the locked candidate or victim")
            admitted, removed = int(doc in gold), int(base[slot] in gold)
            discount = DISCOUNT[slot] / idcg
        gains[arm] = (admitted - removed) * discount
        evidence[arm] = (admitted, removed, admitted*discount, removed*discount)
    positive_available = int(bool(gold.intersection(row["novel"])))
    best = max(((positive_available - int(base[slot] in gold))*DISCOUNT[slot] / idcg for slot in TAIL),
               default=0.) if row["novel"] else None
    fixed_slot = row["fixed_slot"]
    fixed_best = (positive_available - int(base[fixed_slot] in gold))*DISCOUNT[fixed_slot] / idcg if fixed_slot is not None else 0.
    return dict(base=before, gain=gains, evidence=evidence, best=best, fixed_best=fixed_best,
                fixed_edit=fixed_slot is not None, edited={a: row["edits"][a] is not None for a in ARMS})


def summarize(rows, native_task):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["domain"]].append(i)
    names = [f"{a}_vs_{b}" for a, b in CONTRASTS]
    delta = np.asarray([[r["gain"][a] - r["gain"][b] for a,b in CONTRASTS] for r in rows])
    intervals = paired_intervals(rows, [np.asarray(v) for v in groups.values()], delta, list(groups), names,
                                 [r["component"] for r in rows] if native_task else None)

    def macro(values):
        return mean(mean(values[i] for i in ix) for ix in groups.values())

    original = macro([r["base"] for r in rows])
    budgets = {d: sum(rows[i]["fixed_edit"] for i in ix) for d, ix in groups.items()}
    if any(sum(rows[i]["edited"][a] for i in ix) != budgets[d] for d, ix in groups.items() for a in ARMS):
        raise ValueError("An arm changed the archived number of edits in a domain")
    limits = mean(sum(sorted((rows[i]["best"] for i in ix if rows[i]["best"] is not None), reverse=True)[:budgets[d]]) / len(ix)
                  for d, ix in groups.items())
    evidence = {}
    for a in ARMS:
        counts = [r["evidence"][a] for r in rows]
        evidence[a] = dict(admitted=sum(v[0] for v in counts), removed=sum(v[1] for v in counts),
                           admission_ndcg=macro([v[2] for v in counts]), removal_ndcg=macro([v[3] for v in counts]))
    return dict(n=len(rows), edits=sum(budgets.values()), baseline=original,
                scores={a: original + macro([r["gain"][a] for r in rows]) for a in ARMS},
                oracle=dict(fixed_queries_and_victims=macro([r["fixed_best"] for r in rows]),
                            reallocated_queries_and_victims=limits), evidence=evidence, intervals=intervals)


def score(args):
    start = perf_counter()
    packet = load(args.predictions)
    output = {}
    for name, dataset in packet["datasets"].items():
        native_task = name == "reteco"
        rows = dataset["rows"]
        if digest(rows) != dataset["rows_sha256"]:
            raise ValueError("The frozen admission decisions changed")
        if native_task:
            gold, exclusions, overlaps = labels(rows, args.native_data), {}, set()
        else:
            domains = {r["domain"] for r in rows}
            gold, exclusions, overlaps = bright_labels(args.bright_work, args.archive, domains)
        scored = []
        for r in rows:
            d, q = key(r)
            if not native_task and exclusions[d][q].intersection(r["docs"]):
                raise ValueError("An excluded BRIGHT passage entered the common pool")
            positive = gold[d][q]
            lineage = dict(component=r["component"]) if native_task else dict(
                corpus_sha256=r["corpus_sha256"], positive_ids=sorted(positive))
            scored.append(dict(domain=d, qid=q, overlap=(d,q) in overlaps) | lineage | grade(r, positive))
        full = summarize(scored, native_task)
        clean = None
        if not native_task:
            # Carry the already frozen actions through filtering. Allocated arms can have
            # different counts if any flagged question is edited. The paired sensitivity
            # uses only the fixed-mask policies, whose counts still match exactly.
            filtered = [r for r in scored if not r["overlap"]]
            if len(filtered) != 1377:
                raise ValueError("The BRIGHT overlap-held-out set changed")
            clean = summarize_fixed(filtered)
        output[name] = dict(full=full, overlap_removed_fixed=clean,
                            rows=[{k:v for k,v in r.items() if k != "positive_ids"} for r in scored])
        print(name, full["scores"], flush=True)
    save(args.output, dict(results=output, prediction_sha256=file_sha(args.predictions), fit=packet["fit"],
                          cost=dict(freeze_seconds=packet["freeze_seconds"], score_seconds=perf_counter()-start,
                                    model_calls=0, prompt_tokens=0, gpu_seconds=0, gpu_peak_allocated=0, paid_api_calls=0)))


def summarize_fixed(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["domain"]].append(i)
    contrasts = [(a,b) for a,b in CONTRASTS if a.startswith("fixed_")]
    values = np.asarray([[r["gain"][a]-r["gain"][b] for a,b in contrasts] for r in rows])
    return dict(n=len(rows), intervals=paired_intervals(
        rows, [np.asarray(v) for v in groups.values()], values, list(groups),
        [f"{a}_vs_{b}" for a,b in contrasts]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for stage, run, flags in (
        ("freeze", freeze, ("discovery", "heldout", "bright", "native-work", "native-reference", "bright-reference")),
        ("score", score, ("predictions", "archive")),
    ):
        p = sub.add_parser(stage)
        for name in (*flags, "native-data", "bright-work", "output"):
            p.add_argument("--" + name, type=Path, required=True)
        p.set_defaults(run=run)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a fresh output path")
    args.run(args)


if __name__ == "__main__":
    main()
