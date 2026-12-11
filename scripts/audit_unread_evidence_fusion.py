"""Replay pairwise fusion when an evidence ballot can abstain on unread pairs."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from audit_evidence_reading_width import movements
from audit_promotion_landing import external_labels
from audit_truncated_rrf_cutoff import EXTERNAL
from conditional_residual_retrieval import file_sha, load, save
from ir_metrics import ndcg_at_k
from official.scorer import load_qrels
from replay_consensus_head import head
from replay_evidence_ranking_consensus import pair_orders, reciprocal
from replay_incumbent_evidence import key
from replay_marginal_fusion_weights import prepare


NATIVE_SOURCES = ('paired-membership-20261127.tar.gz', 'temporal_conflict_disjoint_confirmation_20261126.tar.gz',
                  'near-adapter-reserve-20261126.tar.gz', 'locked-local-vote-reserve-242-20261126.tar.gz')
ARMS = ('current', 'protected_ordinary', 'protected_exposure', 'global_ordinary', 'global_exposure')
CONTRASTS = tuple((arm, 'current') for arm in ARMS[1:]) + (
    ('protected_exposure', 'protected_ordinary'), ('global_exposure', 'global_ordinary'))


def vote_matrices(ballots, exposed, restricted):
    candidates = list(dict.fromkeys(d for ballot in ballots for d in ballot))
    positions = [{doc: i for i, doc in enumerate(ballot)} for ballot in ballots]
    ranks = np.array([[v.get(d, 10) for d in candidates] for v in positions], dtype=np.int8)
    votes = np.sign(ranks[:, None, :] - ranks[:, :, None])
    assessed = np.array([d in exposed for d in candidates])
    comparable = assessed[:, None] & assessed[None, :]
    ordinary = votes.sum(axis=0)
    allowed = votes.copy()
    allowed[list(restricted)] *= comparable
    return candidates, ranks.sum(axis=0), ordinary, allowed.sum(axis=0)


def best_edit(base, anchor, candidates, net, exposed):
    ids = {d: i for i, d in enumerate(candidates)}
    priority = {d: i for i, d in enumerate(anchor)}
    outsiders = set(candidates) - set(base)
    offers = [(int(net[ids[d], ids[base[slot]]]), slot, -priority[d], d)
              for d in outsiders for slot in range(7, 10) if net[ids[d], ids[base[slot]]] > 0]
    if not offers:
        return base, None
    margin, slot, _, doc = max(offers)
    return base[:slot]+[doc]+base[slot+1:], dict(entrant=doc, incumbent=base[slot], rank=slot+1,
                                               margin=margin, unread=doc not in exposed)


def policies(ballots, proof, read_set, restricted):
    if any(len(set(b)) != len(b) or len(b) != 10 for b in ballots):
        raise ValueError('Expected ten distinct documents per ballot')
    if len(read_set) != 14 or any(not set(ballots[i]) <= read_set for i in restricted):
        raise ValueError('The evidence ballots must come from the fourteen read documents')
    anchor = reciprocal(ballots, 60, top_k=None)

    def final(order):
        return head(order, ballots[-1], proof, True, .5) if proof is not None else order

    base = final(anchor[:10])
    docs, mean_positions, ordinary, masked = vote_matrices(ballots, read_set, restricted)

    def aggregate(net):
        wins = np.sign(net).sum(axis=1)
        indices = sorted(range(len(docs)), key=lambda i: (-wins[i], mean_positions[i]))[:10]
        return [docs[i] for i in indices]

    original_global = aggregate(ordinary)
    if original_global != pair_orders(ballots)['pair_majority']:
        raise ValueError('The usual pairwise majority control changed')
    before, old_edit = best_edit(base, anchor, docs, ordinary, read_set)
    after, new_edit = best_edit(base, anchor, docs, masked, read_set)
    return dict(rankings=dict(zip(ARMS, (base, before, after, final(original_global), final(aggregate(masked))), strict=True)),
                edits={'ordinary': old_edit, 'exposure': new_edit}, changed_pair_margins=int(np.count_nonzero(np.triu(ordinary!=masked, k=1))),
                candidates=docs, read=sorted(read_set))


def freeze(archive, output):
    start = perf_counter()
    datasets, paths = {'native': []}, list(NATIVE_SOURCES)
    for row in prepare(archive):
        ballots = [list(ballot) for group in row['votes'] for ballot in group]
        replay = policies(ballots, row['proof'], set(row['proof']), (1, 2))
        if replay['rankings']['current'] != row['current']:
            raise ValueError(f'Failed to reproduce the maintained native rank for {key(row)}')
        datasets['native'].append({k: row[k] for k in ('domain', 'qid', 'panel')} | replay)
    for dataset, size in EXTERNAL.items():
        filename = f'boundary_replication_{dataset}_rankings_20261203.json.gz'
        paths.append(filename)
        rows = load(archive/filename)['rows']
        if len(rows) != size or len({key(r) for r in rows}) != size:
            raise ValueError(f'Changed {dataset} cohort')
        predictions = []
        for row in rows:
            dense, zero, tuned = row['dense'], row['ranks']['zero'], row['ranks']['tuned']
            if not (len(dense) == len(zero) == len(tuned) == len(set(dense)) == 100 and set(dense) == set(zero) == set(tuned)):
                raise ValueError(f'Expected a shared external top hundred for {key(row)}')
            read_set = set(dense[:10])
            read_set.update([d for d in zero if d not in read_set][:4])
            restricted_list = [d for d in tuned if d in read_set][:10]
            replay = policies([dense[:10], zero[:10], restricted_list], None, read_set, (2,))
            predictions.append({'domain': row['domain'], 'qid': row['qid'], 'panel': dataset} | replay)
        datasets[dataset] = predictions
    save(output, dict(datasets=datasets, sources={p:file_sha(archive/p) for p in paths}, cpu_seconds=perf_counter()-start))


def report(rows, labels, corpus_hash):
    outcomes, clusters, groups = [], [], defaultdict(list)
    for i,row in enumerate(rows):
        domain, qid = key(row)
        gold = labels[domain, qid]
        groups[domain].append(i)
        support = sorted(gold) if corpus_hash else [f'family:{qid.rsplit("_",1)[0]}', *('doc:'+d for d in sorted(gold))]
        clusters.append(dict(corpus_sha256=corpus_hash or domain, positive_ids=support))
        scores = {arm:ndcg_at_k(order,gold) for arm,order in row['rankings'].items()}
        effects = {arm:movements(row['rankings']['current'], order, gold) for arm,order in row['rankings'].items()}
        for arm, move in effects.items():
            delta = sum(move[k] for k in ('admission_ndcg', 'departure_ndcg', 'retained_ndcg'))
            if abs(delta-(scores[arm]-scores['current'])) > 1e-12:
                raise ValueError(f'Discounted movements failed to reproduce {domain}/{qid}/{arm}')
        outcomes.append(dict(domain=domain, qid=qid, panel=row['panel'], scores=scores, effects=effects))
    indices = [np.asarray(group) for group in groups.values()]
    metrics = np.asarray([[r['scores'][arm] for arm in ARMS] for r in outcomes])
    pairs = np.column_stack([metrics[:, ARMS.index(a)]-metrics[:, ARMS.index(b)] for a,b in CONTRASTS])
    intervals = paired_intervals(clusters, indices, pairs, list(groups), [f'{a}_vs_{b}' for a,b in CONTRASTS])
    marginal = np.mean([metrics[g].mean(axis=0) for g in indices], axis=0)
    panels = defaultdict(lambda: defaultdict(list))
    for r in outcomes:
        panels[r['panel']][r['domain']].append(r['scores'])
    by_panel = {name: {arm: mean(mean(r[arm] for r in domain) for domain in domains.values()) for arm in ARMS}
                for name,domains in panels.items()}
    changes = {arm:{feature: mean(mean(outcomes[i]['effects'][arm][feature] for i in group) for group in indices)
                    if feature.endswith('_ndcg') else sum(r['effects'][arm][feature] for r in outcomes)
                    for feature in outcomes[0]['effects'][arm]} for arm in ARMS}
    return dict(scores=dict(zip(ARMS, marginal.tolist(), strict=True)), intervals=intervals, rows=outcomes,
                queries=len(rows), by_panel=by_panel, movements=changes,
                affected_questions=sum(bool(r['changed_pair_margins']) for r in rows),
                changed_pair_margins=sum(r['changed_pair_margins'] for r in rows),
                protected_actions={name:sum(r['edits'][name] is not None for r in rows) for name in ('ordinary','exposure')},
                unread_admissions={name:sum(r['edits'][name] is not None and r['edits'][name]['unread'] for r in rows)
                                   for name in ('ordinary','exposure')})


def score(archive, data, predictions, output):
    start = perf_counter()
    frozen = load(predictions)
    if any(file_sha(archive/n) != digest for n,digest in frozen['sources'].items()):
        raise ValueError('The source rankings changed after prediction')
    results, labels_sha = {}, {}
    for name, rows in frozen['datasets'].items():
        if name == 'native':
            paths = {d:data/d/'qrels_train.txt' for d in sorted({r['domain'] for r in rows})}
            judgments = {d:load_qrels(p) for d,p in paths.items()}
            labels = {key(r):judgments[r['domain']][r['qid']] for r in rows}
            corpus_hash = None
            labels_sha[name] = {d:file_sha(p) for d,p in paths.items()}
        else:
            labels, published, labels_sha[name] = external_labels(archive, name)
            corpus_hash, = {row['corpus_sha256'] for row in published['rows']}
            if labels.keys() != {key(r) for r in rows}:
                raise ValueError(f'Annotation IDs differ from the frozen {name} ranks')
        results[name] = report(rows, labels, corpus_hash)
    estimates = results['native']['intervals']['estimates']
    primary = 'protected_exposure_vs_protected_ordinary'
    advance = (estimates['protected_exposure_vs_current']['point'] >= .005 and estimates[primary]['shared_support_ci95'][0] > 0
               and any(results[d]['intervals']['estimates'][primary]['point'] > 0 for d in EXTERNAL))
    save(output, dict(datasets=results, labels=labels_sha, predictions_sha256=file_sha(predictions), advance=advance,
                      cpu_seconds=perf_counter()-start, added_model_calls=0, input_tokens=0, gpu_seconds=0, paid_api_calls=0))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest='stage', required=True)
    for stage in ('freeze', 'score'):
        sub = stages.add_parser(stage)
        for name in ('archive', 'output', *(('data-root','predictions') if stage == 'score' else ())):
            sub.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    if args.stage == 'freeze':
        freeze(args.archive, args.output)
    else:
        score(args.archive, args.data_root, args.predictions, args.output)


if __name__ == '__main__':
    main()
