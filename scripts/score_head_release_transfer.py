"""Build a shared top-ten score bank for two fixed starting orders."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from lib_reteco import read_trec_run
from replay_independent_evidence_tail import digest, file_digest, write
from score_musique_discount import profile
from score_specialist_shortlists import evidence


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare(transfer):
    begun = perf_counter()
    plan = load(transfer/'transfer-plan.json')
    dataset = plan['dataset']
    root = transfer/'data'/'track1_tempo'/dataset
    with (root/'examples_transfer.jsonl').open(encoding='utf-8') as s:
        texts = {row['id']: row['query'] for line in s for row in (json.loads(line),)}
    candidates = {k: read_trec_run(transfer/f'{k}.trec')
                  for k in ('dense','tuned-ce','tuned-fusion')}
    topics = plan['topic_manifest']
    if digest(topics) != plan['topic_sha256'] or any(r.keys() != texts.keys() for r in candidates.values()):
        raise ValueError('Candidate runs differ from the locked question set')
    held, alternative = {}, {}
    for q, items in candidates['tuned-fusion'].items():
        union = {doc for _,_,doc in items}
        if len(union)!=100 or any(union!={doc for _,_,doc in candidates[k][q]} for k in ('dense','tuned-ce')):
            raise ValueError('Canonical scoring must preserve the dense top 100')
        first_ten = [doc for _,_,doc in items[:10]]
        favorite = next(doc for _,_,doc in candidates['dense'][q] if doc in first_ten)
        held[q] = first_ten
        dense_order = first_ten.copy()
        index = dense_order.index(favorite)
        dense_order[0],dense_order[index] = dense_order[index],dense_order[0]
        alternative[q] = dense_order
    corpus = read_documents(root/'documents.jsonl', {d for order in held.values() for d in order})
    rows = [{'domain': t['group'], 'qid': q, 'panel': 'external',
             'current': held[q], 'docs': held[q], 'query': texts[q],
             'excerpts': [evidence(corpus[d], terms(texts[q]), 'dispersed') for d in held[q]]}
            for t in topics for q in (t['qid'],)]
    return plan, rows, alternative, perf_counter()-begun


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for path in ('transfer','model','output'):
        cli.add_argument('--'+path, required=True, type=Path)
    args = cli.parse_args()
    plan, rows, alternative, prep_seconds = prepare(args.transfer)
    scoring_input = args.output.with_name(f'{plan["dataset"]}-head-inputs.private.json.gz')
    write(scoring_input, {'queries': len(rows), 'per_query': rows})
    bank, cost = profile(args, rows, scoring_input)
    packed = [{k:r[k] for k in ('domain','qid','current')} |
              {'logits': r['new_scores'], 'dense_head_start': alternative[r['qid']]}
              for r in bank['per_query']]
    base = {name: load(args.transfer/f'{name}.json')
            for name in ('dense-profile','dense-meta','tuned-profile','tuned-meta','tuned-fusion-meta')}
    dense, ce = base['dense-profile']['by_stage'], base['tuned-profile']['by_stage']
    if (dense['queries']['model_inputs']!=len(rows) or
            ce['rerank']['model_inputs']!=base['tuned-meta']['pairs_scored'] or
            base['tuned-meta']['queries']!=len(rows)):
        raise ValueError('Base profiles disagree with the output populations')
    payload = {'dataset': plan['dataset'], 'population': {k:v for k,v in plan.items() if k != 'topic_manifest'},
               'run_sha256': file_digest(args.transfer/'tuned-fusion.trec'), 'extra_scorer': bank['model'],
               'extra_reader_cost': cost, 'prepare_seconds': prep_seconds, 'base_profiles': base,
               'score_input_sha256': digest(rows), 'rows': packed}
    write(args.output, payload)
    print(json.dumps({'dataset':plan['dataset'],'extra_reader_cost':cost}), flush=True)


if __name__ == '__main__':
    main()
