"""Score every frozen MuSiQue top-ten member once and profile the shared reader."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from eval_fifth_ranker import score
from lib_reteco import read_trec_run
from replay_independent_evidence_tail import digest, file_digest, write
from score_specialist_shortlists import evidence


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare(transfer):
    start = perf_counter()
    plan = json_file(transfer/'transfer-plan.json')
    topics = plan['topic_manifest']
    if digest(topics) != plan['population_sha256'] or len(topics) != 96:
        raise ValueError('Expected the locked sample')
    root = transfer/'data'/'track1_tempo'/'musique'
    with (root/'examples_transfer.jsonl').open(encoding='utf-8') as stream:
        questions = {r['id']: r['query'] for line in stream for r in (json.loads(line),)}
    rankings = {name: read_trec_run(transfer/f'{name}.trec')
                for name in ('dense','tuned-ce','tuned-fusion')}
    docs = {}
    for q, items in rankings['tuned-fusion'].items():
        all_ids = [d for _,_,d in items]
        if len(set(all_ids)) != 100 or any(
                set(all_ids) != {d for _,_,d in rankings[k][q]} for k in ('dense','tuned-ce')):
            raise ValueError('The canonical candidates changed')
        docs[q] = all_ids[:10]
    if docs.keys() != questions.keys() or docs.keys() != {r['qid'] for r in topics}:
        raise ValueError('The new frozen stack must cover all 96 queries')
    corpus = read_documents(root/'documents.jsonl', {d for order in docs.values() for d in order})
    rows = [{'domain': r['group'], 'qid': q, 'panel': 'external-multihop',
             'current': docs[q], 'docs': docs[q], 'query': questions[q],
             'excerpts': [evidence(corpus[d], terms(questions[q]), 'dispersed') for d in docs[q]]}
            for r in topics for q in (r['qid'],)]
    return plan, rows, perf_counter()-start


def profile(args, rows, path):
    import torch
    from transformers import AutoModelForSequenceClassification

    counts = []
    factory = AutoModelForSequenceClassification
    from_pretrained = factory.from_pretrained

    def record(_module, _positional, kwargs):
        counts.append((kwargs['attention_mask'].shape[0], kwargs['attention_mask'].sum()))

    def attach(*pos, **kwargs):
        model = from_pretrained(*pos, **kwargs)
        model.register_forward_pre_hook(record, with_kwargs=True)
        return model

    factory.from_pretrained = attach
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        bank = score(SimpleNamespace(inputs=path, model=args.model, inside_only=False,
                                     head_tail_from=None, batch_size=16))
    finally:
        factory.from_pretrained = from_pretrained
    torch.cuda.synchronize()
    total = perf_counter()-start
    prompts = sum(count for count,_ in counts)
    tokens = int(torch.stack([mask_sum for _,mask_sum in counts]).sum().item())
    seconds = bank['inference_seconds']
    n = len(rows)
    if prompts != 10*n or len(bank['per_query']) != n:
        raise ValueError('The added cross-encoder must make ten decisions per question')
    cost = {'model_inputs': prompts, 'forward_batches': len(counts),
            'prompt_tokens': tokens, 'generated_tokens': 0,
            'scoring_seconds': seconds, 'total_seconds': total,
            'seconds_per_question': seconds/n, 'questions_per_second': n/seconds,
            'tokens_per_second': tokens/seconds, 'gpu_hours_per_1000': seconds*1000/n/3600,
            'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20,
            'gpu': torch.cuda.get_device_name(), 'batch_size': 16}
    return bank, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('transfer','model','output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    plan, rows, prepare_seconds = prepare(args.transfer)
    inputs = args.output.with_name('external-excerpts.private.json.gz')
    write(inputs, {'queries': len(rows), 'per_query': rows})
    bank, cost = profile(args, rows, inputs)
    combined = [{k:r[k] for k in ('domain','qid','panel','current')} | {'logits': r['new_scores']}
                for r in bank['per_query']]
    base = {k: json_file(args.transfer/f'{k}.json') for k in
            ('dense-profile','dense-meta','tuned-profile','tuned-meta','tuned-fusion-meta')}
    if (base['dense-profile']['by_stage']['docs']['model_inputs'] != plan['documents'] or
            base['dense-profile']['by_stage']['queries']['model_inputs'] != len(rows) or
            base['tuned-profile']['by_stage']['rerank']['model_inputs'] != base['tuned-meta']['pairs_scored']):
        raise ValueError('Base system telemetry disagrees with the run')
    report = {'population': {k:v for k,v in plan.items() if k!='topic_manifest'},
              'frozen_base_run_sha256': file_digest(args.transfer/'tuned-fusion.trec'),
              'scorer_model': bank['model'], 'scorer_input_sha256': digest(rows),
              'prepare_seconds': prepare_seconds, 'extra_reader_cost': cost,
              'base_profiles': base, 'rows': combined}
    write(args.output, report)
    print(json.dumps(cost, indent=2), flush=True)


if __name__ == '__main__':
    main()
