"""Capture the state of a frozen scalar reranker during its ordinary document reads."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from replay_independent_evidence_tail import digest, file_digest, read, write
from score_head_release_transfer import prepare
from score_musique_discount import profile
from train_text_swap import native_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--transfer', type=Path)
    source.add_argument('--inputs', type=Path)
    parser.add_argument('--dataset')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.npz').exists():
        parser.error('Use fresh outputs')
    start = perf_counter()
    plan, base, original = None, None, {}
    if args.archive:
        rows = native_rows(args.archive)
        for row in rows:
            row['docs'] = row['current']
            row['panel'] = str(row['size'])
        for size in (450, 242, 191):
            saved = read(args.archive/f'fifth-ranker-{size}-scores-20261127.json.gz')
            original.update({(r['domain'], r['qid']): r['new_scores'][:10] for r in saved['per_query']})
    elif args.transfer:
        plan, rows, _, _ = prepare(args.transfer)
        base = {name: json.loads((args.transfer/f'{name}.json').read_text(encoding='utf-8')) for name in
                ('dense-profile', 'dense-meta', 'tuned-profile', 'tuned-meta', 'tuned-fusion-meta')}
    else:
        incoming = read(args.inputs)
        rows = incoming['per_query']
        if (not args.dataset or incoming['dataset'] != args.dataset or
                digest(rows) != incoming['input_sha256'] or
                any(r['docs'] != r['current'] or len(set(r['current'])) != 10 for r in rows)):
            raise ValueError('Expected the locked dense-only ten-document inputs')
        plan, base = incoming['population'], incoming['base_profiles']
    private = args.output.with_name(args.output.stem+'.inputs.private.json.gz')
    write(private, {'queries': len(rows), 'per_query': rows})
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.set_num_threads(3)
    chunks, layer = [], {}
    factory = AutoModelForSequenceClassification
    loader = factory.from_pretrained

    def capture(_module, inputs):
        chunks.append(inputs[0].detach().float().cpu().numpy())

    def attach(*pos, **kwargs):
        model = loader(*pos, **kwargs)
        if model.classifier.out_features != 1:
            raise ValueError('Expected a single scalar classifier')
        layer['weight'] = model.classifier.weight.detach().float().cpu().numpy()[0]
        layer['bias'] = float(model.classifier.bias.detach().float().cpu()[0])
        model.classifier.register_forward_pre_hook(capture)
        return model

    factory.from_pretrained = attach
    try:
        bank, cost = profile(SimpleNamespace(model=args.model), rows, private)
    finally:
        factory.from_pretrained = loader
    hidden = np.concatenate(chunks)
    raw = np.concatenate([r['new_scores'] for r in bank['per_query']])
    reconstructed = hidden.astype(np.float64) @ layer['weight'].astype(np.float64) + layer['bias']
    error = abs(reconstructed-raw)
    if hidden.shape != (10*len(rows), len(layer['weight'])) or float(error.max()) > .25:
        raise ValueError('The captured state does not reconstruct the scalar classifier')
    packed = []
    for i, row in enumerate(rows):
        scored = bank['per_query'][i]
        if (row['domain'], row['qid'], row['current']) != (scored['domain'], scored['qid'], scored['current']):
            raise ValueError('The state and score row order changed')
        packed.append({k: row[k] for k in ('domain', 'qid', 'current', 'panel')} |
                      {'size': row.get('size', 'external'), 'logits': scored['new_scores']})
    reference_error = None
    if original:
        reference = np.concatenate([original[r['domain'], r['qid']] for r in rows])
        reference_error = {'mean_absolute': float(abs(reference-raw).mean()),
                           'max_absolute': float(abs(reference-raw).max())}
        if reference_error['max_absolute'] > .25:
            raise ValueError('The ordinary scorer differs from its archived score bank')
    state_path = args.output.with_suffix('.npz')
    np.savez(state_path, hidden=hidden, classifier_weight=layer['weight'], classifier_bias=layer['bias'])
    write(args.output, {'rows': packed, 'row_sha256': digest(packed),
                        'states_sha256': file_digest(state_path), 'state_shape': list(hidden.shape),
                        'classifier_reconstruction_max_error': float(error.max()),
                        'classifier_reconstruction_mean_error': float(error.mean()),
                        'archived_score_error': reference_error, 'extra_reader_cost': cost,
                        'population': {k: v for k, v in plan.items() if k != 'topic_manifest'} if plan else None,
                        'base_profiles': base, 'dataset': plan['dataset'] if plan else 'reteco',
                        'total_seconds': perf_counter()-start})
    print('Saved states', hidden.shape, 'reconstruction max', round(float(error.max()), 6), flush=True)


if __name__ == '__main__':
    main()
