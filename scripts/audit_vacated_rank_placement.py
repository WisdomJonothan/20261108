"""Freeze and score the absolute-rank effect of a fixed evidence admission decision."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels


COHORTS = {'holdout-186': 186, 'confirmation-155': 155}
ARMS = ('original', 'challenger', 'vacated_ranks', 'entrant_oracle')
CONTRASTS = (
    ('vacated_ranks', 'challenger'),
    ('vacated_ranks', 'original'),
    ('entrant_oracle', 'vacated_ranks'),
    ('entrant_oracle', 'original'),
)


def place_in_vacated_ranks(original, challenger):
    if len(original) != 10 or len(challenger) != 10 or len(set(original)) != 10 or len(set(challenger)) != 10:
        raise ValueError('Both lists must contain ten distinct document IDs')
    retained = set(original) & set(challenger)
    entrants = iter(doc for doc in challenger if doc not in retained)
    return [doc if doc in retained else next(entrants) for doc in original]


def freeze(args):
    started = perf_counter()
    source = load(args.input)
    panels, seen = {}, set()
    for name, size in COHORTS.items():
        panels[name] = []
        for row in source['panels'][name]:
            identity = (row['domain'], row['qid'])
            if identity in seen:
                raise ValueError(f'Duplicate identity {identity}')
            seen.add(identity)
            original, challenger = (row['rankings'][arm] for arm in ('original', 'both_raw'))
            in_place = place_in_vacated_ranks(original, challenger)
            panels[name].append(dict(domain=identity[0], qid=identity[1], original=original,
                                     challenger=challenger, vacated_ranks=in_place))
        if len(panels[name]) != size:
            raise ValueError(f'Unexpected topic count in {name}')
    save(args.output, dict(panels=panels, input_sha256=file_sha(args.input),
                           cpu_seconds=perf_counter()-started))


def grade(row, positive):
    original, challenger, in_place = (row[arm] for arm in ARMS[:3])
    retained = set(original) & set(challenger)
    if in_place != place_in_vacated_ranks(original, challenger):
        raise ValueError(f'Invalid frozen replacement for {row["qid"]}')
    entrants = [doc for doc in challenger if doc not in retained]
    ideal_entrants = iter(sorted(entrants, key=lambda doc: doc not in positive))
    oracle = [doc if doc in retained else next(ideal_entrants) for doc in original]
    ranking = dict(zip(ARMS, (original, challenger, in_place, oracle), strict=True))
    scores = {arm: ndcg_at_k(order, positive) for arm, order in ranking.items()}
    shifted = movements(original, challenger, positive)
    fixed = movements(original, in_place, positive)
    entrant_placement = shifted['admission_ndcg'] - fixed['admission_ndcg']
    retained_displacement = shifted['retained_ndcg']
    if abs(scores['challenger'] - scores['vacated_ranks'] - entrant_placement - retained_displacement) > 1e-12:
        raise ValueError(f'Placement attribution does not match nDCG for {row["qid"]}')
    return dict(domain=row['domain'], qid=row['qid'], scores=scores, shifted=shifted, fixed=fixed,
                entrant_placement_ndcg=entrant_placement, retained_displacement_ndcg=retained_displacement,
                membership_changed=bool(entrants), retained_head_losses=len(retained & positive &
                    (set(original[:3]) - set(challenger[:3]))),
                retained_head_gains=len(retained & positive & (set(challenger[:3]) - set(original[:3]))),
                positive_entrants_in_top3=len((set(challenger[:3]) - retained) & positive),
                positive_entrants_in_vacated_top3=len((set(in_place[:3]) - retained) & positive))


def summarize(rows, support):
    domains = sorted({row['domain'] for row in rows})
    groups = [np.array([i for i, row in enumerate(rows) if row['domain'] == d]) for d in domains]

    def macro(values):
        return float(np.mean([values[group].mean() for group in groups]))

    metrics = np.array([[row['scores'][a] - row['scores'][b] for a, b in CONTRASTS] for row in rows])
    moves = {m: macro(np.array([row[m] for row in rows]))
             for m in ('entrant_placement_ndcg', 'retained_displacement_ndcg')}
    counts = {m: sum(row[m] for row in rows) for m in (
        'membership_changed', 'retained_head_losses', 'retained_head_gains',
        'positive_entrants_in_top3', 'positive_entrants_in_vacated_top3',
    )}
    intervals = paired_intervals(support, groups, metrics, domains, [f'{a}_vs_{b}' for a, b in CONTRASTS])
    return dict(queries=len(rows), domains=domains, counts=counts, placement=moves, intervals=intervals,
                scores={a: macro(np.array([row['scores'][a] for row in rows])) for a in ARMS}, rows=rows)


def score(args):
    started = perf_counter()
    frozen = load(args.predictions)
    if file_sha(args.input) != frozen['input_sha256']:
        raise ValueError('Original prediction bundle changed after the freeze')
    domains = {row['domain'] for panel in frozen['panels'].values() for row in panel}
    paths = {d: args.data_root/d/'qrels_train.txt' for d in domains}
    gold = {d: load_qrels(path) for d, path in paths.items()}
    panels = {}
    for name, expected in COHORTS.items():
        rows, support = [], []
        for row in frozen['panels'][name]:
            d, q = row['domain'], row['qid']
            relevant = gold[d][q]
            rows.append(grade(row, relevant))
            support.append(dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_', 1)[0],
                                                               *('doc:'+doc for doc in sorted(relevant))]))
        if len(rows) != expected:
            raise ValueError(f'Unexpected topic count in {name}')
        panels[name] = summarize(rows, support)
    effects = [panel['intervals']['estimates']['vacated_ranks_vs_original'] for panel in panels.values()]
    advance = (
        min(effect['point'] for effect in effects) > 0
        and max(effect['point'] for effect in effects) >= .005
        and effects[1]['shared_support_ci95'][0] > 0
    )
    save(args.output, dict(panels=panels, advance=advance, prediction_sha256=file_sha(args.predictions),
                           label_sha256={d: file_sha(path) for d, path in sorted(paths.items())},
                           cpu_seconds=perf_counter()-started, model_calls=0, prompt_tokens=0,
                           gpu_seconds=0, api_cost=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('freeze', 'score'))
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--predictions', type=Path)
    cli.add_argument('--data-root', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage == 'freeze':
        freeze(args)
    else:
        if args.predictions is None or args.data_root is None:
            cli.error('Scoring needs frozen predictions and the data root')
        score(args)


if __name__ == '__main__':
    main()
