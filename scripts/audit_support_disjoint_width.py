"""Lock evidence width on a TRAIN reserve outside both width discovery cohorts."""

import argparse
from collections import Counter
from pathlib import Path

from audit_evidence_reading_width import indexed, write_inputs
from audit_grade_budget_reallocation import CONFIG, HOLDOUT, source, verify_original
from conditional_residual_retrieval import file_sha, load, save
from replay_incumbent_evidence import key


PANEL = 'support-disjoint-183'
POOL = ('evidence_feedback_20261126', r'feedback-aligned-held-audit')
POPULATIONS = {'reserve-109': 109, 'reserve-242': 242, HOLDOUT: 186}


def prepare(args):
    root = args.archive_dir
    overlap_path = root/'evidence_cohort_overlap_20261211.json.gz'
    overlap = load(overlap_path)
    topics = {panel: indexed([r for r in overlap['rows'] if r['panel'] == panel]) for panel in POPULATIONS}
    if {panel: len(group) for panel,group in topics.items()} != POPULATIONS:
        raise ValueError('The width study requires both discovery cohorts and the original 186')
    components = {r['component'] for panel in ('reserve-109', 'reserve-242') for r in topics[panel].values()}
    discovery_text = {r['text_sha256'] for panel in ('reserve-109', 'reserve-242') for r in topics[panel].values()}
    discovery_families = {(r['domain'],r['family']) for panel in ('reserve-109','reserve-242') for r in topics[panel].values()}
    excluded = {q for q,r in topics[HOLDOUT].items() if r['component'] in components}
    if len(excluded) != 3 or any(r['text_sha256'] in discovery_text or (r['domain'],r['family']) in discovery_families
                                 for r in topics[HOLDOUT].values()):
        raise ValueError('The prospective width cohort has unexpected discovery overlap')
    config, fingerprints = CONFIG[HOLDOUT], {overlap_path.name:file_sha(overlap_path)}
    candidates = source(root,POOL,fingerprints)
    proof = source(root,config['original'],fingerprints,grades=True)
    votes = source(root,config['votes'],fingerprints)
    archive, pattern, policy = config['final']
    archived = source(root,(archive,pattern),fingerprints)
    if not candidates.keys() == proof.keys() == votes.keys() == archived.keys() == topics[HOLDOUT].keys():
        raise ValueError('Require the same 186 keys in the candidate and scoring archives')
    rows = []
    for q, row in sorted(candidates.items()):
        if q in excluded:
            continue
        grades = proof[q]['observations']
        ballot = votes[q]['rankings']
        target = archived[q]['rankings'][policy]
        verify_original(list(grades),grades,ballot,target)
        original = row['original']
        if (len(original) != len(set(original)) or len(original) != 60 or row['split'] != 'train'
                or not (set(grades) | set(ballot['pointwise'])) <= set(original)):
            raise ValueError(f'Expected a complete archived sixty-document shortlist for {q}')
        docs = [*grades, *(doc for doc in original if doc not in grades)]
        rows.append(dict(domain=q[0], qid=q[1], split='train', cohort=row['cohort'], docs=docs,
                         archived=target, upstream=ballot['current'], pointwise=ballot['pointwise']))
    counts = Counter(r['domain'] for r in rows)
    if len(rows) != 183 or len(counts) != 13 or min(counts.values()) < 5:
        raise ValueError('Unexpected number of eligible questions or domains')
    args.panel = PANEL
    write_inputs(args,rows,13,dict(archives=fingerprints,domain_counts=counts,
                                  shared_support_exclusions=[dict(domain=d,qid=q) for d,q in sorted(excluded)]))


def materialize(args):
    lock = load(args.lock)
    if lock['panel'] != PANEL or len(indexed(lock['rows'])) != 183:
        raise ValueError('Use the published 183-question lock')
    args.panel = PANEL
    write_inputs(args,[dict(row) for row in lock['rows']],13,{},expected=lock)


def adjudicate(args):
    lock = load(args.lock)
    ranks = load(args.predictions)
    result = load(args.results)
    keys = {key(r) for r in lock['rows']}
    if (lock['panel'] != PANEL or result['panel'] != PANEL or len(keys) != 183
            or keys != {key(r) for r in ranks['rows']} or keys != {key(r) for r in result['rows']}
            or ranks['lock_sha256'] != file_sha(args.lock) or result['prediction_sha256'] != file_sha(args.predictions)
            or ranks['direct_only'] or len(result['domains']) != 13):
        raise ValueError('Require the fully measured isolated panel and frozen rankings')
    effects = result['intervals']['estimates']
    effect = effects['consensus_60_vs_consensus_14']
    omissions = effect['leave_one_collection_out']
    archived_delta = effects['consensus_60_vs_archived']['point']
    passed = (effect['point']>=.005 and effect['shared_support_ci95'][0]>0
              and min(omissions.values())>0 and archived_delta>0)
    save(args.output,dict(panel=PANEL,primary=effect,archived_delta=archived_delta,advance=passed,
                          results_sha256=file_sha(args.results)))
    print('60 versus 14 on 183', effect['point'], effect['shared_support_ci95'], 'advance',passed)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode',required=True)
    for mode, flags in (('prepare',('archive-dir','work','data-root','output')),
                        ('materialize',('lock','work','data-root')),
                        ('adjudicate',('lock','predictions','results','output'))):
        cmd = modes.add_parser(mode)
        for flag in flags:
            cmd.add_argument('--'+flag,type=Path,required=True)
    args = cli.parse_args()
    if args.mode != 'materialize' and args.output.exists():
        cli.error('Use a fresh output path')
    {'prepare':prepare,'materialize':materialize,'adjudicate':adjudicate}[args.mode](args)


if __name__=='__main__':
    main()
