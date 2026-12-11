"""Report fixed wide-reader sensitivities to domain mix and shared-support queries."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_bright_boundary_transfer import paired_intervals
from conditional_residual_retrieval import file_sha, load, save


PANELS = ('reserve-109', 'reserve-242')


def key(row):
    return row['domain'], row['qid']


def summarize(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['domain']].append(i)
    index = [np.array(indices) for indices in groups.values()]
    values = np.array([[r['score_difference']] for r in rows])
    blocks = [dict(corpus_sha256=row['domain'], positive_ids=[f'family:{row["family"]}',
              *('doc:'+doc for doc in row['positive_ids'])]) for row in rows]
    scores = {domain: dict(queries=len(indices), gain=float(values[indices].mean()),
                          macro_contribution=float(values[indices].mean())/len(groups))
              for domain,indices in sorted(groups.items())}
    intervals = paired_intervals(blocks, index, values, list(groups), ['crossed_vs_original'])
    return dict(queries=len(rows), domains=scores, paired=intervals['estimates']['crossed_vs_original'])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panel', choices=PANELS, required=True)
    for name in ('cohorts','results','output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    cohort = load(args.cohorts)
    scoring = load(args.results)
    membership = {key(r): r for r in cohort['rows'] if r['panel'] == args.panel}
    if len(scoring['rows']) != len(membership) or {key(r) for r in scoring['rows']} != membership.keys():
        raise ValueError('Expected every scored topic in the locked panel')
    other = PANELS[1] if args.panel == PANELS[0] else PANELS[0]
    shared = {row['component'] for row in cohort['rows'] if row['panel'] == other}
    shared_domains = set(cohort['panels'][PANELS[0]]['domains']) & set(cohort['panels'][PANELS[1]]['domains'])
    rows = [membership[key(r)] | {'score_difference': r['scores']['crossed']-r['scores']['original']}
            for r in scoring['rows']]
    subsets = dict(full=rows, common_domains=[r for r in rows if r['domain'] in shared_domains],
                   newly_covered_domains=[r for r in rows if r['domain'] not in shared_domains],
                   support_disjoint=[r for r in rows if r['component'] not in shared])
    results = {name: summarize(rows) for name,rows in subsets.items() if rows}
    if abs(results['full']['paired']['point']-scoring['intervals']['estimates']['crossed_vs_original']['point'])>1e-12:
        raise ValueError('The frozen primary estimate did not replay')
    save(args.output, dict(panel=args.panel, subsets=results,
                           sources={'cohorts':file_sha(args.cohorts),'results':file_sha(args.results)},
                           model_calls=0, prompt_tokens=0, gpu_seconds=0, api_cost=0))


if __name__ == '__main__':
    main()
