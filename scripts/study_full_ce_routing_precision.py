"""Run a fixed-topic joint precision audit of full-question CE and its six-action selector."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, __version__ as transformers_version

from build_maintained_shortlists import at_ranks, read_text
from expand_actions3 import DOMAINS, propose_actions, read_run
from score_anchor_inference import file_sha, write_checkpoint
from score_full_ce_inference import score_topics


PLANS = ('bf16', 'bf16_repeat', 'fp32')
KEYS = ('slot', 'incumbent', 'challenger')


def priority_key(domain, qid):
    return hashlib.sha256(f'full-ce-routing-20261211|{domain}|{qid}'.encode()).hexdigest()


def prepare(root, archive_runs):
    datasets, lineage = {}, {}
    started = perf_counter()
    for domain in DOMAINS:
        folder = root/'data/track1_tempo'/domain
        sources = dict(topics=folder/'examples_dev.jsonl', corpus=folder/'documents.jsonl',
                       dense=root/'runs'/f'dense_mxbai_{domain}_dev.trec', base=root/'runs'/f'sub_sft_e2bc_{domain}_dev.trec',
                       historical=archive_runs/f'fusion100_full_ce_s17_20261115_{domain}_dev_ce.trec')
        with sources['topics'].open(encoding='utf-8') as stream:
            candidates = [json.loads(line) for line in stream if line.strip()]
        topics = sorted(candidates, key=lambda r: priority_key(domain,r['id']))[:2]
        dense, base, archive = (read_run(sources[name]) for name in ('dense','base','historical'))
        pools = {r['id']: at_ranks(dense[r['id']],100) for r in topics}
        assert len(topics) == 2 and len(pools) == 2
        for qid, pool in pools.items():
            assert len(pool) == 100 and set(pool) == archive[qid].keys() == set(at_ranks(base[qid],100))
        texts = read_text(sources['corpus'], set().union(*map(set,pools.values())))
        datasets[domain] = dict(topics=topics, pool=pools, texts=texts,
                                dense={q:dense[q] for q in pools}, base={q:at_ranks(base[q],10) for q in pools},
                                archive={q:archive[q] for q in pools})
        lineage[domain] = {kind:file_sha(path) for kind,path in sources.items()}
        print('Prepared',domain,flush=True)
    return datasets, lineage, perf_counter()-started


def identify(actions):
    return [tuple(row[k] for k in KEYS) for row in actions]


def proposals(top, dense, values):
    order = identify(propose_actions(top,dense,values,18,'prior',None))
    head_first = [a for _, a in sorted(enumerate(order),key=lambda pair:(pair[1][0],pair[0]))][:6]
    return dict(eighteen=order, six=head_first, straight_six=order[:6])


def compare(top, dense, original, current):
    assert original.keys() == current.keys()
    changes = [abs(current[d][1]-original[d][1]) for d in original]
    old_top, new_top = at_ranks(original,10),at_ranks(current,10)
    control_order = {doc:(rank,original[doc][1]) for doc,(rank,_) in current.items()}
    control_scores = {doc:(rank,current[doc][1]) for doc,(rank,_) in original.items()}
    baseline = proposals(top,dense,original)
    cases = {'full':current,'ranks_only':control_order,'scores_only':control_scores}
    audit = {}
    for p, values in cases.items():
        changed = proposals(top,dense,values)
        audit[p] = {stage:dict(order_equal=before==changed[stage], shared=len(set(before)&set(changed[stage])),
                               proposed=changed[stage]) for stage,before in baseline.items()}
    return dict(mean_abs_logit_error=sum(changes)/len(changes), max_abs_logit_error=max(changes),
                changed_logits=sum(x!=0 for x in changes), top10_order_equal=old_top==new_top,
                top10_shared=len(set(old_top)&set(new_top)), controls=audit, reference=baseline)


def summarize(records):
    names = records[0]['comparisons']
    result = {}
    for name in names:
        rows = [r['comparisons'][name] for r in records]
        same = {}
        for control in ('full','ranks_only','scores_only'):
            same[control] = {}
            for stage, width in (('eighteen',18),('six',6),('straight_six',6)):
                checks = [r['controls'][control][stage] for r in rows]
                same[control][stage] = dict(exact_order=sum(r['order_equal'] for r in checks),
                    exact_membership=sum(r['shared']==width for r in checks), mean_shared=sum(r['shared'] for r in checks)/len(checks))
        result[name] = dict(max_abs_logit_error=max(r['max_abs_logit_error'] for r in rows),
            mean_abs_logit_error=sum(r['mean_abs_logit_error'] for r in rows)/len(rows),
            exact_top10=sum(r['top10_order_equal'] for r in rows),
            same_top10_members=sum(r['top10_shared']==10 for r in rows), results=same)
    return result


def replay_decisions(records, archive):
    """Replay the six-action gate where every proposed action has an archived judgment."""
    historical = {(r['domain'],r['qid']): r['actions'] for r in archive['budgets']['18']['per_query']}
    results = {}
    for comparison in ('historical_to_bf16','historical_to_fp32'):
        outcomes = []
        for row in records:
            key = row['domain'],row['qid']
            history = historical[key]
            by_action = {tuple(a[k] for k in KEYS): a for a in history}
            old = row['comparisons'][comparison]['reference']['six']
            current = row['comparisons'][comparison]['controls']['full']['six']['proposed']
            assert [tuple(a) for a in old] == identify(sorted(history,key=lambda a:(a['slot'],-a['prior']))[:6])

            def decide(actions):
                scored = [by_action[tuple(a)] for a in actions]
                winner = max((a for a in scored if a['agree'] and a['mp'] > .5),key=lambda a:a['mp'],default=None)
                return None if winner is None else tuple(winner[k] for k in KEYS)

            missing = [a for a in current if tuple(a) not in by_action]
            before = decide(old)
            after = decide(current) if not missing else None
            outcomes.append(dict(domain=key[0],qid=key[1],missing_actions=missing,old=before,new=after,
                                 decision_equal=None if missing else before==after))
        results[comparison] = dict(rows=outcomes, replayable=sum(not row['missing_actions'] for row in outcomes),
                                   exact_decision=sum(row['decision_equal'] is True for row in outcomes),
                                   changed_decision=sum(row['decision_equal'] is False for row in outcomes))
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('root','archive-runs','model','work','output'):
        cli.add_argument(f'--{name}',type=Path,required=True)
    cli.add_argument('--actions-archive',type=Path,help='Replay acceptance where the archived judge scored every new action')
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh report path')
    args.work.mkdir(parents=True,exist_ok=True)
    datasets,lineage,prepare_seconds = prepare(args.root,args.archive_runs)
    model_sha = file_sha(args.model/'model.safetensors')
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    torch.set_float32_matmul_precision('highest')
    predictions, costs = {}, {}
    selected = [(domain,r['id']) for domain in DOMAINS for r in datasets[domain]['topics']]
    for plan in PLANS:
        dtype = torch.float32 if plan=='fp32' else torch.bfloat16
        path = args.work/f'{plan}.json'
        signature = dict(selected=[list(k) for k in selected], model_sha256=model_sha, data=lineage,
                         dtype=str(dtype), gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers_version)
        if path.exists():
            existing = json.loads(path.read_text(encoding='utf-8'))
            if existing['signature'] != signature:
                raise ValueError(f'Checkpoint input mismatch for {plan}')
            predictions[plan] = existing['outputs']
            costs[plan] = existing['cost']
            continue
        started = perf_counter()
        model = AutoModelForSequenceClassification.from_pretrained(args.model,dtype=dtype,
                                                                      local_files_only=True).eval().to('cuda')
        torch.cuda.synchronize()
        load_seconds = perf_counter()-started
        torch.cuda.reset_peak_memory_stats()
        output, ledger = {}, {}
        for domain, data in datasets.items():
            output[domain],ledger[domain] = score_topics(data['topics'],data['pool'],data['texts'],tokenizer,model)
            print('Completed',plan,domain,flush=True)
        cost = dict(domains=ledger, load_seconds=load_seconds,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        write_checkpoint(path,dict(outputs=output,cost=cost,signature=signature))
        predictions[plan],costs[plan] = output,cost
        del model
        torch.cuda.empty_cache()

    records = []
    for domain,qid in selected:
        data = datasets[domain]
        old = data['archive'][qid]
        bf, repeat, fp = ({doc:(i,round(value,6)) for i,(doc,value) in enumerate(predictions[plan][domain][qid],1)}
                          for plan in PLANS)
        pairs = {'historical_to_bf16':(old,bf),'bf16_repeat':(bf,repeat), 'bf16_to_fp32':(bf,fp),
                 'historical_to_fp32':(old,fp)}
        records.append(dict(domain=domain,qid=qid,comparisons={k:compare(data['base'][qid],data['dense'][qid],a,b)
                       for k,(a,b) in pairs.items()}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report = dict(rows=records,summary=summarize(records), topics=len(records),
        model_sha256=model_sha,source_sha256=lineage,costs=costs,prepare_seconds=prepare_seconds,
        hardware=torch.cuda.get_device_name(),torch=torch.__version__,transformers=transformers_version)
    if args.actions_archive:
        report['decision_replay'] = replay_decisions(records,json.loads(args.actions_archive.read_text(encoding='utf-8')))
        report['actions_archive_sha256'] = file_sha(args.actions_archive)
    write_checkpoint(args.output,report)


if __name__ == '__main__':
    main()
