"""Predict a promotion's discounted gain from its ordered document crossings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analyze_bright_boundary_transfer import paired_intervals
from audit_consensus_promotion import DISCOUNT, features, position, promote
from audit_direct_promotion import GRADE_ARCHIVE, REFERENCE, VOTE_ARCHIVE, holdout_records
from conditional_residual_retrieval import file_sha, load, save
from official.scorer import load_qrels, ndcg_at_k
from replay_anchor_fallback import discounted_changes
from replay_incumbent_evidence import PANELS, key, macro
from replay_marginal_fusion_weights import prepare


CONTRASTS = (('context_sum', 'current'), ('context_sum', 'context_single'),
             ('context_sum', 'plain_sum'), ('context_sum', 'direct_full'))
WEIGHTS = np.asarray(DISCOUNT)
STEPS = WEIGHTS[:-1]-WEIGHTS[1:]


def comparisons(row):
    docs, x = features(row)
    values = dict(zip(docs, np.asarray(x, dtype=float), strict=True))
    before = row['current']
    indices, basic, contextual = [], [], []
    for doc in sorted(row['proof']):
        i = position(before, doc)
        for k in range(i):
            incumbent = before[k]
            pair = values[doc]-values[incumbent]
            indices.append((doc, k, incumbent))
            basic.append(pair)
            contextual.append([*pair, WEIGHTS[k], WEIGHTS[i], *(pair*WEIGHTS[k])])
    return indices, {'plain': np.asarray(basic), 'context': np.asarray(contextual)}


def fit_models(rows, matrices, qrels, held):
    training = [row for row in rows if row['domain'] != held]
    by_domain = Counter(r['domain'] for r in training)
    matrices_by_arm, outcomes, weights = defaultdict(list), [], []
    for row in training:
        q = key(row)
        indices, packet = matrices[q]
        gold = qrels[q[0]][q[1]]
        outcomes.extend(int(d in gold)-int(x in gold) for d, _, x in indices)
        weights.extend([1/(by_domain[q[0]]*len(indices))]*len(indices))
        for arm, array in packet.items():
            matrices_by_arm[arm].append(array)
    weights = np.asarray(weights, dtype=float)
    weights *= len(weights)/weights.sum()
    fits = {}
    for name, chunks in matrices_by_arm.items():
        x = np.concatenate(chunks)
        scale = StandardScaler().fit(x, sample_weight=weights)
        ridge = Ridge(alpha=8).fit(scale.transform(x), outcomes, sample_weight=weights)
        fits[name] = (scale, ridge)
    return fits, len(outcomes)


def actions(current, indices, margins):
    winners = {rule: (0., None) for rule in ('single', 'sum')}
    candidates = defaultdict(list)
    for (doc, k, _), margin in zip(indices, margins, strict=True):
        candidates[doc].append((k, margin))
    for doc, pairs in candidates.items():
        end = position(current, doc)
        accumulated = np.cumsum([STEPS[k]*m for k, m in reversed(pairs)])[::-1]
        for (k, margin), net in zip(pairs, accumulated, strict=True):
            for rule, value in (('single', margin*(WEIGHTS[k]-WEIGHTS[end])), ('sum', net)):
                if value > winners[rule][0]+1e-12:
                    winners[rule] = (float(value), [doc, k])
    return winners


def freeze(training, transfer, labels, prior):
    all_rows = training+transfer
    old = {key(row): row for row in prior}
    matrices = {key(row): comparisons(row) for row in all_rows}
    if len(matrices) != len(all_rows) or old.keys() != matrices.keys():
        raise ValueError('Require the same disjoint populations and rankings as the direct comparison')
    rows, clocks = [], {}
    for d in sorted(labels):
        started = perf_counter()
        models, fitted_pairs = fit_models(training, matrices, labels, d)
        fit_time = perf_counter()-started
        started = perf_counter()
        for row in all_rows:
            if row['domain'] != d:
                continue
            q = key(row)
            current = row['current']
            if current != old[q]['rankings']['current']:
                raise ValueError(f'Different fixed comparator for {q}')
            ranks = {name: old[q]['rankings'][name] for name in ('current', 'direct_full', 'matched_full')}
            indices, packet = matrices[q]
            predictions, chosen = {}, {}
            for name, (scale, learner) in models.items():
                margin = np.clip(learner.predict(scale.transform(packet[name])), -1., 1.)
                predictions[name] = margin.tolist()
                for rule, (value, move) in actions(current, indices, margin).items():
                    arm = f'{name}_{rule}'
                    ranks[arm] = promote(current, *move) if move else current
                    chosen[arm] = dict(move=move, predicted_dcg_gain=value)
            rows.append({k: row[k] for k in ('domain', 'qid', 'panel')} |
                        dict(rankings=ranks, chosen=chosen, margins=predictions))
        clocks[d] = dict(fit_seconds=fit_time, prediction_seconds=perf_counter()-started, fitting_pairs=fitted_pairs)
    memory = psutil.Process().memory_info()
    return dict(rows=rows, clocks=clocks, peak_working_set_mib=getattr(memory, 'peak_wset', memory.rss)/2**20,
                neural_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0)


def evaluate(rows, sources, labels):
    q_to_source = {key(row): row for row in sources}
    if len(rows) != len(q_to_source) or {key(row) for row in rows} != q_to_source.keys():
        raise ValueError('Unexpected held-out population')
    report_rows, calibration, selected_calibration = [], defaultdict(list), defaultdict(list)
    for row in rows:
        d, q = key(row)
        positive = labels[d][q]
        original = q_to_source[d, q]['current']
        indices, _ = comparisons(q_to_source[d, q])
        before = ndcg_at_k(original, positive)
        outcomes = {name: ndcg_at_k(ranking, positive) for name, ranking in row['rankings'].items()}
        effects = discounted_changes(original, row['rankings']['context_sum'], positive)
        for name, margin in row['margins'].items():
            for (doc, k, incumbent), value in zip(indices, margin, strict=True):
                actual = int(doc in positive)-int(incumbent in positive)
                group = 'first' if k == 0 else 'ranks_2_to_5' if k < 5 else 'ranks_6_to_10'
                calibration[(row['panel'],name,group)].append((actual-value)**2)
        for name, decision in row['chosen'].items():
            if decision['move']:
                doc, start = decision['move']
                actual = sum(STEPS[k]*(int(doc in positive)-int(original[k] in positive))
                             for k in range(start, position(original, doc)))
                norm = WEIGHTS[:min(10,len(positive))].sum()
                if abs(actual/norm-(outcomes[name]-before)) > 1e-12:
                    raise ValueError(f'Crossings do not reconstruct the official score for {d}/{q}/{name}')
                destination = 'first' if start == 0 else 'ranks_2_to_10'
                selected_calibration[(row['panel'], name, destination)].append(
                    (decision['predicted_dcg_gain'], actual))
        report_rows.append(dict(domain=d, qid=q, panel=row['panel'], scores=outcomes, effects=effects,
                                first_rank={name:(ranks[0]!=original[0]) for name,ranks in row['rankings'].items()}))
    subsets = {name:[r for r in report_rows if r['panel'] == name] for name in sorted({r['panel'] for r in report_rows})}
    subsets['crossfit-506'] = [r for r in report_rows if r['panel'] != 'archived-186']
    summaries = {}
    for name, population in subsets.items():
        metrics = {arm:macro(population, arm) for arm in population[0]['scores']}
        first_changes = {arm:sum(r['first_rank'][arm] for r in population) for arm in metrics}
        sums = {part:macro([r | {'scores':r['effects']} for r in population], part)
                for part in ('added_documents', 'removed_documents', 'retained_documents')}
        summary = dict(n=len(population), scores=metrics, first_changes=first_changes, attribution=sums)
        if name in ('crossfit-506', 'archived-186'):
            domains = sorted({r['domain'] for r in population})
            groups = [np.array([i for i, r in enumerate(population) if r['domain'] == domain]) for domain in domains]
            clusters = [dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0],
                                                            *('doc:'+doc for doc in sorted(labels[d][q]))])
                        for d,q in map(key,population)]
            values = np.asarray([[r['scores'][a]-r['scores'][b] for a,b in CONTRASTS] for r in population])
            names = [f'{a}_vs_{b}' for a,b in CONTRASTS]
            summary['contrasts'] = paired_intervals(clusters, groups, values, domains, names)
        summaries[name] = summary
    contrast = summaries['archived-186']['contrasts']['estimates']
    advance = (contrast['context_sum_vs_current']['shared_support_ci95'][0] > 0 and
               all(v['point'] > 0 for key_,v in contrast.items() if key_ != 'context_sum_vs_current') and
               all(summaries[group]['scores']['context_sum'] > summaries[group]['scores']['current']
                   for group,_,_ in PANELS))
    errors = {'/'.join(key_):dict(pairs=len(values), mse=float(np.mean(values))) for key_,values in calibration.items()}
    selected = {}
    for group, values in selected_calibration.items():
        observed = np.asarray(values)
        selected['/'.join(group)] = dict(edits=len(values), predicted_dcg=float(observed[:, 0].mean()),
                                        actual_dcg=float(observed[:, 1].mean()),
                                        positive_edits=int((observed[:, 1] > 1e-12).sum()),
                                        negative_edits=int((observed[:, 1] < -1e-12).sum()))
    return dict(summary=summaries, calibration=errors, selected_calibration=selected, advance=advance, rows=report_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--step', choices=('predict','evaluate'), required=True)
    for name in ('archive-dir','data-root','prior','predictions'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    destination = args.predictions if args.step == 'predict' else args.output
    if destination is None or destination.exists():
        parser.error('Use a fresh output path')
    started = perf_counter()
    training, transfer = prepare(args.archive_dir), holdout_records(args.archive_dir)
    paths = {d:args.data_root/d/'qrels_train.txt' for d in sorted({r['domain'] for r in training})}
    labels = {d:load_qrels(p) for d,p in paths.items()}
    prior = load(args.prior)
    sources = [*(args.archive_dir/f'{release}.tar.gz' for _,release,_ in PANELS),
               *(args.archive_dir/f for f in (REFERENCE,VOTE_ARCHIVE,GRADE_ARCHIVE,'paired-membership-20261127.tar.gz')),
               *paths.values(), args.prior]
    lineage = {f'{p.parent.name}/{p.name}':file_sha(p) for p in sources}
    if args.step == 'predict':
        with threadpool_limits(limits=1):
            result = freeze(training,transfer,labels,prior['rows'])
        result.update(lineage=lineage,total_seconds=perf_counter()-started)
    else:
        frozen = load(args.predictions)
        if frozen['lineage'] != lineage:
            raise ValueError('Source file changed after predictions were frozen')
        result = evaluate(frozen['rows'],training+transfer,labels)
        result.update(predictions_sha256=file_sha(args.predictions),evaluation_seconds=perf_counter()-started)
        print({k:v['scores'] for k,v in result['summary'].items()} | {'advance':result['advance']})
    save(destination,result)


if __name__ == '__main__':
    main()
