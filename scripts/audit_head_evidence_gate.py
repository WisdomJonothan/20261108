"""Judge frozen first-place proposals using the original candidate and incumbent texts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from audit_live_pair_routing import PINNED_WEIGHTS, TOKENIZER_SHA
from audit_live_pair_routing import row_id as key
from build_maintained_shortlists import read_text
from expand_actions3 import B, score
from score_anchor_inference import file_sha, load, write_checkpoint


def temporal_prompt(row, pair, contextual, reverse):
    additional = (' Check every explicit time condition for the part of the query that a passage addresses.'
                  ' Prefer evidence about the requested event and its temporal relation.'
                  ' A shared date or entity alone gives no support for that relation.')
    return B.prompt(row, pair, contextual, reverse).replace('\nQuestion:', additional+'\nQuestion:', 1)


def fixed_rows(source):
    result = []
    for row in source['rows']:
        move = row['chosen']['context_sum']['move']
        if move and move[1] == 0:
            current, changed = (row['rankings'][arm] for arm in ('current', 'context_sum'))
            if changed[0] != move[0] or current[0] == changed[0]:
                raise ValueError(f'Stale selected move for {key(row)}')
            result.append({k: row[k] for k in ('domain', 'qid', 'panel')} |
                          dict(incumbent=current[0], challenger=changed[0]))
    n = sum(r['panel'] == 'archived-186' for r in result)
    if len(result) != 90 or n != 19 or len({key(r) for r in result}) != 90:
        raise ValueError('Expected the registered 71 plus 19 head moves')
    return sorted(result, key=key)


def prepare(args):
    from conditional_residual_retrieval import load as load_gzip
    from score_specialist_shortlists import evidence

    sample = fixed_rows(load_gzip(args.prior))
    private, inputs = [], {}
    for domain in sorted({row['domain'] for row in sample}):
        group = [row for row in sample if row['domain'] == domain]
        root = args.data_root/domain
        qids = {row['qid'] for row in group}
        wanted = {r[k] for r in group for k in ('incumbent', 'challenger')}
        corpus, topics = root/'documents.jsonl', root/'examples_train.jsonl'
        text = read_text(corpus, wanted)
        with topics.open(encoding='utf-8') as stream:
            source = (json.loads(line) for line in stream if line.strip())
            questions = {r['id']: B.strip_html(r['query']) for r in source if r['id'] in qids}
        inputs[domain] = {p.name: file_sha(p) for p in (corpus, topics)}
        for row in group:
            question = questions[row['qid']]
            vocabulary = B.terms(question)
            action = {k: row[k] for k in ('incumbent', 'challenger')}
            action.update(inc_text=evidence(text[action['incumbent']], vocabulary, 'dispersed'),
                          ch_text=evidence(text[action['challenger']], vocabulary, 'dispersed'))
            private.append(row | dict(query=question, actions=[action]))
    prior_sha = file_sha(args.prior)
    write_checkpoint(args.fixture, dict(rows=private, prior_sha256=prior_sha))
    write_checkpoint(args.output, dict(rows=sample, prior_sha256=prior_sha, source_sha256=inputs,
                                       fixture_sha256=file_sha(args.fixture)))


def infer(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    fixture, locked = load(args.fixture), load(args.lock)
    if locked['fixture_sha256'] != file_sha(args.fixture) or fixture['prior_sha256'] != locked['prior_sha256']:
        raise ValueError('The private input differs from the locked sample')
    weights = {p.name: file_sha(p) for p in sorted(args.model.glob('*.safetensors'))}
    tokenizer_sha = file_sha(args.model/'tokenizer.json')
    if args.pinned and (weights != PINNED_WEIGHTS or tokenizer_sha != TOKENIZER_SHA):
        raise ValueError('Pinned weights or tokenizer do not agree')
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    net = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, torch_dtype=torch.bfloat16).to('cuda').eval()
    options = [tokenizer.encode(choice, add_special_tokens=False) for choice in 'ABC']
    if any(len(ids) != 1 for ids in options):
        raise ValueError('Expected single-token A/B/C answer choices')
    torch.cuda.synchronize()
    load_seconds = perf_counter()-started
    rows = fixture['rows']
    if [{k: r[k] for k in locked['rows'][0]} for r in rows] != locked['rows']:
        raise ValueError('Input row identities or order changed')
    costs, outputs = {}, [r.copy() for r in locked['rows']]
    for name, builder in (('generic', B.prompt), ('temporal', temporal_prompt)):
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        ledger = dict(batches=0, prompt_tokens=0, padded_tokens=0, prompt_tokens_by_query=[0]*len(rows))
        ledger['prompts'] = score(net, tokenizer, rows, 16, [x[0] for x in options],
                                  cost=ledger, prompt_builder=builder)
        if ledger['prompts'] != 2*len(rows):
            raise ValueError('Both orders must be scored for all fixed pairs')
        ledger.update(seconds=perf_counter()-started, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        costs[name] = ledger
        for output, row in zip(outputs, rows, strict=True):
            output[name] = row['actions'][0].pop('p')
        print(name, {k:v for k,v in ledger.items() if k!='prompt_tokens_by_query'}, flush=True)
    write_checkpoint(args.output, dict(rows=outputs, costs=costs, model_sha256=weights, tokenizer_sha256=tokenizer_sha,
                                       lock_sha256=file_sha(args.lock), pinned=args.pinned, load_seconds=load_seconds,
                                       hardware=torch.cuda.get_device_name(), torch=torch.__version__, transformers=__version__))


def winners(probs):
    result = []
    for side in ('fwd', 'rev'):
        scores = probs[side]
        best = max(scores.values())
        tied = [name for name, value in scores.items() if value == best]
        result.append(tied[0] if len(tied) == 1 else 'tie')
    return result


def approves(probs):
    return winners(probs) == ['challenger', 'challenger'] and sum(p['challenger'] for p in probs.values()) > 1.


def evaluate(args):
    import numpy as np

    from analyze_bright_boundary_transfer import paired_intervals
    from conditional_residual_retrieval import load as load_gzip, save
    from official.scorer import load_qrels, ndcg_at_k
    from replay_anchor_fallback import discounted_changes
    from replay_incumbent_evidence import macro

    frozen = load_gzip(args.prior)
    packet, locked = load(args.predictions), load(args.lock)
    if file_sha(args.lock) != packet['lock_sha256'] or file_sha(args.prior) != locked['prior_sha256']:
        raise ValueError('Predictions do not match the frozen source inputs')
    sample = fixed_rows(frozen)
    expected = [r.copy() for r in packet['rows']]
    for row in expected:
        for arm in ('generic','temporal'):
            row.pop(arm)
    if sample != locked['rows'] or expected != sample:
        raise ValueError('The output comparison population changed')
    pairs = {key(x):x for x in packet['rows']}
    labels = {d:load_qrels(args.data_root/d/'qrels_train.txt') for d in {x['domain'] for x in frozen['rows']}}
    rows, decisions = [], []
    for record in frozen['rows']:
        d, q = key(record)
        positive = labels[d][q]
        prior, move = (record['rankings'][n] for n in ('current','context_sum'))
        judged = pairs.get((d,q))
        rankings = dict(current=prior, all_head_moves=move if judged else prior)
        for name in ('generic','temporal'):
            rankings[name] = move if judged and approves(judged[name]) else prior
        scores = {name:ndcg_at_k(rank, positive) for name,rank in rankings.items()}
        rows.append(dict(domain=d, qid=q, panel=record['panel'], scores=scores))
        if judged:
            side = {name:judged[name] in positive for name in ('incumbent','challenger')}
            decisions.append(dict(domain=d, qid=q, panel=record['panel'], pair_positive=side,
                                  winners={n:winners(judged[n]) for n in ('generic','temporal')},
                                  approved={n:approves(judged[n]) for n in ('generic','temporal')},
                                  effect=discounted_changes(prior, move, positive), change=scores['all_head_moves']-scores['current']))
    differences = (('temporal','current'), ('temporal','generic'), ('generic','current'))
    report = {}
    for panel in ('506','186'):
        group = [r for r in rows if (r['panel']=='archived-186') == (panel=='186')]
        chosen = [r for r in decisions if (r['panel']=='archived-186') == (panel=='186')]
        domains = sorted({r['domain'] for r in group})
        indices = [np.array([i for i,r in enumerate(group) if r['domain']==d]) for d in domains]
        clusters = [dict(corpus_sha256=d, positive_ids=['family:'+q.rsplit('_',1)[0],
                                                       *('doc:'+v for v in sorted(labels[d][q]))]) for d,q in map(key,group)]
        values = np.array([[r['scores'][a]-r['scores'][b] for a,b in differences] for r in group])
        marked = [r for r in chosen if sum(r['pair_positive'].values()) == 1]
        relation = Counter()
        for r in chosen:
            relative = (int(r['pair_positive']['challenger']) - int(r['pair_positive']['incumbent']))
            pair = {1:'challenger_only', -1:'incumbent_only', 0:'equal_qrels'}[relative]
            effect = 'improve' if r['change'] > 1e-12 else 'decline' if r['change'] < -1e-12 else 'tie'
            relation[f'{pair}/{effect}'] += 1
        summary = {}
        for arm in ('generic','temporal'):
            accepted = [r for r in chosen if r['approved'][arm]]
            summary[arm] = dict(approved=len(accepted), order_agreement=sum(len(set(r['winners'][arm]))==1 for r in chosen),
                                correct_order_consensus=sum(r['winners'][arm] == [next(k for k,v in r['pair_positive'].items() if v)]*2
                                                            for r in marked),
                                helpful=sum(r['change']>1e-12 for r in accepted), harmful=sum(r['change'] < -1e-12 for r in accepted),
                                retained_position_change=sum(r['effect']['retained_documents'] for r in accepted))
        report[panel] = dict(scores={name:macro(group,name) for name in group[0]['scores']}, actionable=len(chosen),
                             exactly_one_positive=len(marked), decisions=summary, pair_and_move=dict(relation),
                             contrasts=paired_intervals(clusters,indices,values,domains,[f'{a}_vs_{b}' for a,b in differences]))
    contrasts = [r['contrasts']['estimates'] for r in report.values()]
    advance = (packet['pinned'] and all(t[n]['point']>0 for t in contrasts for n in ('temporal_vs_current','temporal_vs_generic')) and
               report['186']['contrasts']['estimates']['temporal_vs_current']['shared_support_ci95'][0]>0)
    save(args.output, dict(panels=report, decisions=decisions, pinned=packet['pinned'], advance=advance,
                           prediction_sha256=file_sha(args.predictions)))
    print({p:r['scores'] for p,r in report.items()}, 'Advance:', advance, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='step', required=True)
    prepare_cli = modes.add_parser('prepare')
    infer_cli = modes.add_parser('infer')
    eval_cli = modes.add_parser('evaluate')
    for parser,names in ((prepare_cli, ('data-root','prior','fixture','output')),
                         (infer_cli, ('fixture','lock','model','output')),
                         (eval_cli, ('prior','lock','data-root','predictions','output'))):
        for name in names:
            parser.add_argument(f'--{name}', type=Path, required=True)
    infer_cli.add_argument('--pinned', action='store_true')
    args = cli.parse_args()
    if args.output.exists() or (args.step=='prepare' and args.fixture.exists()):
        cli.error('Use fresh output files')
    {'prepare':prepare,'infer':infer,'evaluate':evaluate}[args.step](args)


if __name__ == '__main__':
    main()
