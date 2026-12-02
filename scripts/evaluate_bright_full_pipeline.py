"""Grade the locked twelve-collection BRIGHT matrix only after every run is frozen.

This program intentionally has no partial/domain option. Gold is opened only after
all rankings, their identities, and legal query inventories have been validated.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from conditional_residual_retrieval import load, save, file_sha
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


def ndcg(rank, positive, k=10):
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = float(discount[:min(len(positive), k)].sum())
    return sum(float(discount[i]) for i, doc in enumerate(rank[:k]) if doc in positive) / ideal if ideal else 0.


def contrast_names():
    return {
        'query_adaptation_with_zero_ce': {'adapted/zero_fusion': 1, 'frozen/zero_fusion': -1},
        'query_adaptation_with_tuned_ce': {'adapted/tuned_fusion': 1, 'frozen/tuned_fusion': -1},
        'ce_tuning_with_frozen_queries': {'frozen/tuned_fusion': 1, 'frozen/zero_fusion': -1},
        'ce_tuning_with_adapted_queries': {'adapted/tuned_fusion': 1, 'adapted/zero_fusion': -1},
        'full_core_change': {'adapted/tuned_fusion': 1, 'frozen/zero_fusion': -1},
        'interaction': {'adapted/tuned_fusion': 1, 'adapted/zero_fusion': -1,
                        'frozen/tuned_fusion': -1, 'frozen/zero_fusion': 1},
    }


def components(rows):
    """Shared gold documents link queries; document IDs are scoped by corpus SHA."""
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        for doc in row['positive_ids']:
            key = (row['corpus_sha256'], doc)
            if key in seen:
                a, b = root(i), root(seen[key])
                parent[a] = b
            else:
                seen[key] = i
    labels = [root(i) for i in range(len(rows))]
    unique = {key: i for i, key in enumerate(sorted(set(labels)))}
    return np.array([unique[key] for key in labels])


def summarize(rows, draws):
    groups = [np.array([i for i, r in enumerate(rows) if r['domain'] == domain]) for domain in DOMAINS]
    assert all(len(g) for g in groups)
    arms = sorted(rows[0]['ndcg10'])
    matrix = np.array([[r['ndcg10'][arm] for arm in arms] for r in rows])
    per_domain = {domain: {arm: float(matrix[g, j].mean()) for j, arm in enumerate(arms)}
                  for domain, g in zip(DOMAINS, groups)}
    macro = np.mean([matrix[g].mean(0) for g in groups], axis=0)
    recipes = contrast_names()
    weights = np.array([[recipe.get(arm, 0) for arm in arms] for recipe in recipes.values()]).T
    differences = matrix @ weights
    point = np.mean([differences[g].mean(0) for g in groups], axis=0)
    rng = np.random.default_rng(20261202)
    query_samples = np.zeros((draws, len(recipes)))
    for g in groups:
        selected = rng.choice(g, size=(draws, len(g)), replace=True)
        query_samples += differences[selected].mean(1) / len(groups)
    cluster = components(rows)
    count = int(cluster.max()) + 1
    # Resample shared-support components globally. The same component receives
    # one multiplicity across collections, preserving cross-collection links.
    rng = np.random.default_rng(20261203)
    cluster_samples = []
    attempts = 0
    while len(cluster_samples) < draws:
        attempts += 1
        multiplicity = np.bincount(rng.integers(0, count, count), minlength=count)[cluster]
        if any(multiplicity[g].sum() == 0 for g in groups):
            continue
        cluster_samples.append(np.mean([np.average(differences[g], axis=0, weights=multiplicity[g])
                                        for g in groups], axis=0))
        if attempts > draws * 100:
            raise RuntimeError('Too many component samples omit a collection')
    cluster_samples = np.asarray(cluster_samples)
    standard_error = query_samples.std(axis=0, ddof=1)
    scaled_error = np.divide(np.abs(query_samples-point), standard_error,
                             out=np.zeros_like(query_samples), where=standard_error > 1e-15)
    simultaneous_radius = float(np.quantile(scaled_error.max(axis=1), .95)) * standard_error
    contrasts = {}
    for j, name in enumerate(recipes):
        domain_changes = np.array([differences[g, j].mean() for g in groups])
        contrasts[name] = dict(delta=float(point[j]),
            paired_query_ci95=np.quantile(query_samples[:, j], [.025, .975]).tolist(),
            simultaneous_six_contrast_query_ci95=[float(point[j]-simultaneous_radius[j]), float(point[j]+simultaneous_radius[j])],
            shared_support_component_sensitivity_ci95=np.quantile(cluster_samples[:, j], [.025, .975]).tolist(),
            per_domain=dict(zip(DOMAINS, domain_changes.tolist())),
            leave_one_domain_out={domain: float(np.delete(domain_changes, i).mean()) for i, domain in enumerate(DOMAINS)})
    return dict(queries=len(rows), collection_macro_ndcg10=dict(zip(arms, macro.tolist())),
        per_collection_ndcg10=per_domain, contrasts=contrasts,
        recall100={domain: {encoder: float(np.mean([rows[i]['recall100'][encoder] for i in g]))
                           for encoder in ('frozen', 'adapted')} for domain, g in zip(DOMAINS, groups)},
        zero_positive_candidate_queries={domain: {encoder: sum(rows[i]['recall100'][encoder] == 0 for i in g)
                                                 for encoder in ('frozen', 'adapted')} for domain, g in zip(DOMAINS, groups)},
        shared_support=dict(components=count, largest_component=int(np.bincount(cluster).max()),
                            bootstrap_attempts=attempts, identity='corpus SHA256 and gold document ID'))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--draws', type=int, default=10000)
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    public = Path(__file__).resolve().parents[1] / 'results/analysis'
    legal = load(a.work / 'queries.private.json.gz')
    assert digest(legal['rows']) == legal['input_sha256']
    overlap_audit = json.loads((public / 'bright_query_shingle_overlap_20261202.json').read_text())
    assert overlap_audit['no_gold_read'] and overlap_audit['query_sha256'] == legal['query_sha256']
    lexical_overlap = {(r['bright_domain'],r['bright_qid']) for r in overlap_audit['matches']}
    source_manifest = json.loads((public / 'bright_full_pipeline_sources_20261202.json').read_text())
    source_hashes = {(r['domain'], r['kind']): r['sha256'] for r in source_manifest['sources'] if 'sha256' in r}
    locked, profiles = {}, {}
    for domain in DOMAINS:
        path = public / f'bright_full_pipeline_{domain}_rankings_20261202.json.gz'
        assert path.exists(), f'Gold remains closed: missing frozen rankings for {domain}'
        packet = load(path)
        assert packet['no_gold_read'] and digest(packet['rows']) == packet['sha256']
        expected = [str(r['qid']) for r in legal['rows'] if r['domain'] == domain]
        assert [str(r['qid']) for r in packet['rows']] == expected
        retrieval = load(a.work / domain / 'retrieval.json.gz')
        assert retrieval['sha256'] == packet['retrieval_sha256'] == digest(retrieval['rows'])
        assert all(len(rank) == len(set(rank)) == 100 for row in packet['rows'] for rank in row['ranks'].values())
        locked[domain] = dict(packet=packet, retrieval=retrieval, file_sha256=file_sha(path))
        profiles[domain] = json.loads((a.work / domain / 'document-profile.json').read_text())
    # No gold access occurs above this line. The exact twelve frozen file hashes
    # form the grading manifest and must be preserved with the report.
    import pyarrow.parquet as pq
    rows = []
    for domain in DOMAINS:
        folder = a.work / domain
        source_path = folder / 'examples.private.parquet'
        assert file_sha(source_path) == source_hashes[domain, 'examples']
        gold = pq.read_table(source_path, columns=['id', 'gold_ids', 'excluded_ids']).to_pylist()
        lookup = {str(r['id']): r for r in gold}
        for rankrow, source in zip(locked[domain]['packet']['rows'], locked[domain]['retrieval']['rows'], strict=True):
            target = lookup[str(rankrow['qid'])]
            positive = set(target['gold_ids'])
            excluded = set(target['excluded_ids'] or [])
            assert positive and not positive.intersection(excluded)
            assert all(not excluded.intersection(rank) for rank in rankrow['ranks'].values())
            rows.append(dict(domain=domain, qid=rankrow['qid'], positive_ids=sorted(positive),
                native_exact_overlap=rankrow['native_exact_overlap'],
                lexical_source_overlap=(domain,rankrow['qid']) in lexical_overlap,
                corpus_sha256=profiles[domain]['signature']['corpus_sha256'],
                ndcg10={arm: ndcg(rank, positive) for arm, rank in rankrow['ranks'].items()},
                recall100={encoder: len(positive.intersection(source['pools'][encoder])) / len(positive)
                           for encoder in ('frozen', 'adapted')}))
    assert len(rows) == 1384
    clean = [r for r in rows if not r['native_exact_overlap']]
    assert len(clean) == 1381
    lexical_clean = [r for r in clean if not r['lexical_source_overlap']]
    assert len(lexical_clean) == overlap_audit['remaining_queries'] == 1377
    report = dict(scope='Independent BRIGHT full-corpus core pipeline, separate from RETECO official dev',
        metric='Binary nDCG@10, equal twelve-collection macro; official BRIGHT run.py/retrievers.py semantics',
        bootstrap_draws=a.draws, frozen_file_sha256={d: v['file_sha256'] for d, v in locked.items()},
        full=summarize(rows, a.draws), exact_native_query_overlap_removed=summarize(clean, a.draws),
        exact_or_lexical_source_overlap_removed=summarize(lexical_clean, a.draws),
        caveat='Fixed transfer with documented earlier project benchmark exposure; no selection from these results')
    save(a.output, report)
    save(a.work / 'graded-query-metrics.private.json.gz', dict(rows=rows, sha256=digest(rows)))
    print(json.dumps(report['full']['collection_macro_ndcg10'], indent=2))


if __name__ == '__main__':
    main()
