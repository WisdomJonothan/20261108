"""Account for frozen opportunities lost at each stage of rank-eight judging."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_head_evidence_gate import approves, winners
from audit_retained_evidence_pair import ARMS, decide, key
from conditional_residual_retrieval import file_sha, load, save


PANELS = ('reserve-109', 'reserve-242', 'reteco_351')
GROUPS = ('visible_event', 'event_only_outside_excerpt', 'no_grounded_event_label')
STAGES = ('neither_order', 'only_one_order', 'probability_threshold', 'lost_to_other_offer', 'selected_positive')


def decision_stage(offers, chosen):
    if not offers:
        raise ValueError('A repairable query needs at least one judged-positive candidate')
    if any(approves(pair) for pair in offers.values()):
        return 'selected_positive' if chosen in offers else 'lost_to_other_offer'
    views = [winners(pair) for pair in offers.values()]
    if ['challenger', 'challenger'] in views:
        return 'probability_threshold'
    if any('challenger' in choices for choices in views):
        return 'only_one_order'
    return 'neither_order'


def trace(visibility, prediction, evaluation):
    topic = key(visibility)
    if visibility['panel'] != prediction['panel'] or visibility['panel'] != evaluation['panel']:
        raise ValueError(f'Source panel mismatch for {topic}')
    documents = {d['docid']: d for d in visibility['documents']}
    incumbent = prediction['current'][7]
    if (set(documents) != {incumbent, *prediction['offers']} or len(documents) != 5
            or documents[incumbent]['role'] != 'incumbent'
            or any(documents[d]['role'] != 'challenger' for d in prediction['offers'])
            or prediction['current'] != evaluation['rankings']['current']):
        raise ValueError(f'Mismatched offers or incumbent for {topic}')
    positive = {d for d in prediction['offers'] if documents[d]['positive']}
    repairable = bool(positive) and not documents[incumbent]['positive']
    if repairable != (visibility['oracle_gain'] > 0) or repairable != (visibility['rank8_group'] in GROUPS):
        raise ValueError(f'Inconsistent oracle for {topic}')
    outcome = {}
    for arm in ARMS:
        order = decide(prediction, arm, approves)
        if order != evaluation['rankings'][arm]:
            raise ValueError(f'Failed replay for {topic}/{arm}')
        chosen = order[7]
        label_delta = int(documents[chosen]['positive']) - int(documents[incumbent]['positive'])
        ndcg_delta = evaluation['scores'][arm] - evaluation['scores']['current']
        if (label_delta == 0 and abs(ndcg_delta) > 1e-12) or (label_delta != 0 and label_delta * ndcg_delta <= 0):
            raise ValueError(f'Judged labels conflict with score change for {topic}/{arm}')
        if label_delta > 0 and not isclose(ndcg_delta, visibility['oracle_gain'], abs_tol=1e-12):
            raise ValueError(f'Helpful action has incorrect gain for {topic}/{arm}')
        offers = {d: pair for d, pair in zip(prediction['offers'], prediction[arm], strict=True) if d in positive}
        outcome[arm] = dict(stage=decision_stage(offers, chosen) if repairable else None,
                            selected=chosen if chosen != incumbent else None, label_delta=label_delta,
                            ndcg_delta=ndcg_delta)
    return dict(domain=topic[0], qid=topic[1], panel=visibility['panel'], oracle_gain=visibility['oracle_gain'],
                group=visibility['rank8_group'], arms=outcome)


def summarize(rows, reference):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['domain']].append(row)

    def macro(value):
        return mean(mean(value(row) for row in domain) for domain in grouped.values())

    total = macro(lambda row: row['oracle_gain'])
    if not isclose(total, reference['rank8_total_gain'], abs_tol=1e-12):
        raise ValueError('The fixed-offer ceiling differs from the visibility audit')
    arms = {}
    for arm in ARMS:
        cells = {}
        for group in GROUPS:
            counts = Counter(row['arms'][arm]['stage'] for row in rows if row['group'] == group)
            gains = {stage: macro(lambda row: row['oracle_gain'] if row['group'] == group
                                  and row['arms'][arm]['stage'] == stage else 0.) for stage in STAGES}
            cells[group] = dict(counts={stage: counts[stage] for stage in STAGES}, gains=gains)
        stage_gains = {stage: sum(cells[g]['gains'][stage] for g in GROUPS) for stage in STAGES}
        helpful = macro(lambda row: max(row['arms'][arm]['ndcg_delta'], 0.))
        if (not isclose(sum(stage_gains.values()), total, abs_tol=1e-12)
                or not isclose(stage_gains['selected_positive'], helpful, abs_tol=1e-12)):
            raise ValueError(f'Opportunity accounting failed for {arm}')
        arms[arm] = dict(groups=cells, stage_gains=stage_gains,
                         stage_counts={s: sum(cells[g]['counts'][s] for g in GROUPS) for s in STAGES},
                         realized_loss=macro(lambda row: min(row['arms'][arm]['ndcg_delta'], 0.)),
                         helpful_actions=sum(row['arms'][arm]['label_delta'] > 0 for row in rows),
                         harmful_actions=sum(row['arms'][arm]['label_delta'] < 0 for row in rows))
    return dict(queries=len(rows), domains=len(grouped), oracle_gain=total, arms=arms)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('visibility', 'predictions', 'evaluation', 'output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    started = perf_counter()
    paths = {n: getattr(args, n) for n in ('visibility', 'predictions', 'evaluation')}
    fingerprints = {n: file_sha(path) for n, path in paths.items()}
    visibility, predictions, evaluation = (load(path) for path in paths.values())
    with gzip.open(args.predictions, 'rb') as stream:
        fingerprints['prediction_payload'] = sha256(stream.read()).hexdigest()
    if evaluation['predictions_sha256'] != fingerprints['prediction_payload'] or not predictions['pinned']:
        raise ValueError('The published probabilities and evaluations must match')
    bundles = visibility['rows'], predictions['rows'], evaluation['records']
    indexed = [{key(row): row for row in rows} for rows in bundles]
    if not all(i.keys() == indexed[0].keys() and len(i) == len(rows) == 351
               for i, rows in zip(indexed, bundles, strict=True)):
        raise ValueError('Expected identical source IDs across 351 TRAIN questions')
    rows = [trace(*(bundle[topic] for bundle in indexed)) for topic in sorted(indexed[0])]
    panels = {name: summarize([row for row in rows if row['panel'] == name or name == 'reteco_351'],
                              visibility['panels'][name]) for name in PANELS}
    save(args.output, dict(rows=rows, panels=panels, sources=fingerprints, cpu_seconds=perf_counter()-started,
                           model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))


if __name__ == '__main__':
    main()
