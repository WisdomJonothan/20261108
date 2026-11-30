"""Frozen CE response only: no relevance labels, accuracy or fusion estimates."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from train_ce_fusion import clean_query, split_raw_query, compose_query, window_texts

    root = Path(__file__).resolve().parents[1]
    base = root / 'results' / 'ce_ft' / args.tag
    cfg = json.loads((base / 'config.json').read_text(encoding='utf8'))
    if cfg.get('window_mode') != 'max' or cfg.get('eval_win_limit', 0) != 0:
        raise ValueError('This scorer reproduces all-window max evaluation only')
    if cfg.get('eval_qvariants'):
        raise ValueError('Query variant ensemble is not supported')
    groups = {}
    raw_input = args.input.read_bytes()
    for line in raw_input.decode('utf8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row['variant'] not in ('original', 'modified'):
            raise ValueError('Unexpected variant')
        group = groups.setdefault(row['pair_id'], {'original': [], 'modified': []})
        group[row['variant']].append(row)
    for pair, group in groups.items():
        original, modified = group['original'], group['modified']
        assert original and modified, pair
        ids = [r['doc_id'] for r in original]
        assert len(set(ids)) == len(ids), pair
        assert ids == [r['doc_id'] for r in modified], pair
        for variant in group.values():
            assert len({r['query'] for r in variant}) == 1, pair
            assert all(r['pool_doc_ids'] == ids for r in variant), pair
        assert all(a['document'] == b['document'] for a, b in zip(original, modified)), pair
    dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[cfg['dtype']]
    tok = AutoTokenizer.from_pretrained(base / 'best')
    model = AutoModelForSequenceClassification.from_pretrained(base / 'best', torch_dtype=dtype).eval().cuda()
    result = {'tag': args.tag, 'config': cfg, 'input_sha256': hashlib.sha256(raw_input).hexdigest(),
              'protocol': 'same fixed evidence pool, CE only, all windows, maximum pooling',
              'limitations': ['No judged rewritten relevance: response and rank changes only.',
                             'Small relevance-enriched pools: z scores are descriptive and sensitive to pool composition.',
                             'Title extraction follows training helper; plain text without <p> is entirely a title.',
                             'No dense scores, fusion estimates or accuracy metrics.'], 'pairs': {}}
    with torch.inference_mode():
        for pair, group in groups.items():
            scored = {}
            for variant, rows in group.items():
                title, body = split_raw_query(rows[0]['query'])
                qt = compose_query(clean_query(title), clean_query(body), cfg['q_mode'], cfg['q_cap_words'])
                qt = tok.decode(tok(qt, add_special_tokens=False)['input_ids'][:cfg['q_cap']])
                flat, spans = [], []
                for row in rows:
                    windows = window_texts(tok, row['document'], cfg['win'], cfg['stride'])
                    assert windows
                    spans.append((len(flat), len(flat) + len(windows)))
                    flat.extend(windows)
                values = []
                for start in range(0, len(flat), cfg['pool_chunk']):
                    chunk = flat[start:start + cfg['pool_chunk']]
                    enc = tok([qt] * len(chunk), chunk, padding=True, truncation=True,
                              max_length=cfg['max_len'], return_tensors='pt').to('cuda')
                    logits = model(**enc).logits
                    assert logits.numel() == len(chunk), logits.shape
                    values.extend(logits.flatten().float().cpu().tolist())
                scores = np.array([max(values[a:b]) for a, b in spans])
                assert np.isfinite(scores).all(), pair
                order = np.argsort(-scores, kind='stable')
                ranks = np.empty(len(scores), dtype=int)
                ranks[order] = np.arange(1, len(scores) + 1)
                std = float(scores.std())
                scored[variant] = {'effective_query': qt, 'raw_query_has_body_markup': '<p>' in rows[0]['query'],
                    'scores': scores.tolist(), 'z_scores': ((scores - scores.mean()) / max(std, 1e-8)).tolist(),
                    'std': std, 'ranks': ranks.tolist(), 'windows': [b-a for a,b in spans]}
            a, b = scored['original'], scored['modified']
            result['pairs'][pair] = {'variants': scored, 'pool_doc_ids': [r['doc_id'] for r in group['original']],
                'effective_query_unchanged': a['effective_query'] == b['effective_query'],
                'documents': [{'doc_id': row['doc_id'], 'score_original': a['scores'][i],
                    'score_modified': b['scores'][i], 'delta_score': b['scores'][i]-a['scores'][i],
                    'rank_original': a['ranks'][i], 'rank_modified': b['ranks'][i],
                    'rank_improvement': a['ranks'][i]-b['ranks'][i]} for i,row in enumerate(group['original'])]}
            print(args.tag, pair, 'complete', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')

if __name__ == '__main__':
    main()
