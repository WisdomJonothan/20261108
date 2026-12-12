"""Separate limits from score ordering and from a single decision boundary."""

import argparse
from collections import Counter, defaultdict
import json
from math import isclose, nextafter, inf
from pathlib import Path

from conditional_residual_retrieval import file_sha, load, save


def accuracy(pairs, threshold):
    return sum(w * (int(a>threshold)+int(b<=threshold))/2 for a,b,w in pairs)


def bounds(pairs, fitted):
    scale = sum(w for _,_,w in pairs)
    unit = [(a,b,w/scale) for a,b,w in pairs]
    scores = sorted({value for a,b,_ in unit for value in (a,b)})
    candidates = [nextafter(scores[0],-inf),*scores]
    return dict(
        comparisons=len(unit),
        default=accuracy(unit,0.),
        pilot_boundary=accuracy(unit,fitted),
        ideal_single_boundary=max(accuracy(unit,t) for t in candidates),
        ideal_per_comparison_boundary=.5+.5*sum(w for a,b,w in unit if a>b),
        strictly_correct_order=sum(w for a,b,w in unit if a>b),
    )


def selective_accuracy(pairs, confidence, coverage):
    bins = defaultdict(lambda: [0.,0.])
    for a,b,w in pairs:
        bucket = bins[confidence(a,b)]
        bucket[0] += w
        bucket[1] += w * (float(a>b)+.5*float(a==b))
    target = sum(w for _,_,w in pairs)*coverage
    remaining = target
    correct = 0.
    for _,(weight,hits) in sorted(bins.items(),reverse=True):
        take = min(remaining,weight)
        correct += take * hits/weight
        remaining -= take
        if remaining <= 1e-12:
            break
    return correct/target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native","native-results","external","external-results","external-lock","thresholds","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    native,native_grade,external,external_grade,fit = map(
        load,(args.native,args.native_results,args.external,args.external_results,args.thresholds))
    lock = json.loads(args.external_lock.read_text(encoding="utf-8"))
    if (native_grade["measured_sha256"] != file_sha(args.native)
            or external_grade["measured_sha256"] != file_sha(args.external)
            or external["lock_sha256"] != file_sha(args.external_lock)
            or {native_grade["thresholds_sha256"],external_grade["thresholds_sha256"]}
               != {file_sha(args.thresholds)}):
        raise ValueError("Score and threshold packets do not agree")
    bank = {(r["qid"],r["docid"]):r["logits"] for r in external["rows"]}
    pairs_per_question = Counter((q,t) for q,t,_,_ in lock["cases"])
    output = {}
    coverage = {}
    for arm,result in native["arms"].items():
        keep = [r for r in result["rows"] if not any(r["pilot_overlap"].values())]
        native_pairs = [(r["supported_score"],r["unsupported_score"],1.) for r in keep]
        external_pairs = []
        for q,t,d,e in lock["cases"]:
            w = .5 / pairs_per_question[q,t]
            external_pairs.extend([(bank[q,d][arm],bank[q,e][arm],w),
                                   (bank[t,e][arm],bank[t,d][arm],w)])
        boundary = fit["calibration"][arm]["threshold"]
        within = bounds(native_pairs,boundary)
        other = bounds(external_pairs,boundary)
        if (not isclose(within["pilot_boundary"],native_grade["reports"][arm]["strict"]["accuracy_fitted"])
                or not isclose(other["pilot_boundary"],
                               external_grade["metrics"][arm]["retained_threshold"]["balanced_accuracy"])):
            raise ValueError("The diagnostic does not reproduce the previously frozen grading")
        output[arm] = {"native":within,"musique":other}
        coverage[arm] = {
            task:{str(fraction):dict(
                margin=selective_accuracy(pairs,lambda a,b: abs(a-b),fraction),
                yes_level=selective_accuracy(pairs,max,fraction))
                  for fraction in (.25,.50,.75,1.)}
            for task,pairs in (("native",native_pairs),("musique",external_pairs))
        }
    save(args.output,dict(results=output,
                          coverage_analysis=coverage,
                          description="Test-label bounds for diagnosis only; thresholds are not chosen for decisions."))
    print(output,flush=True)


if __name__ == "__main__":
    main()
