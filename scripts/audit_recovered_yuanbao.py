"""Audit a fixed, batch-aligned live Yuanbao sample against the maintained score bank."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from eval_anchor_reranker import write_checkpoint
from eval_evidence_reasoner import select_evidence_pool
from predict_maintained_consensus import archived_dev, identity, predict
from score_anchor_inference import file_sha


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sample-lock','live','model','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    public = args.repo/'results/analysis'
    archive = archived_dev(public)
    locked = load(args.sample_lock)
    assert file_sha(public/'reasoner_candidate_official_scores_20261126.tar.gz') == locked['reference_sha256']
    grouped = defaultdict(list)
    for row in archive:
        grouped[row['domain']].append(row)
    selected = []
    for pair in locked['pairs']:
        i = pair['source_topic_offset']
        domain = pair['domain']
        saved = grouped[domain][i:i+2]
        assert [r['qid'] for r in saved] == pair['qid'] and (i*60)%24 == 0
        selected.extend(saved)
    live = load(args.live)
    assert live['model_revision'] == '0101299a7937a016848d8d55b092f6e31cfa312d'
    scores = {identity(row):row['scores'] for row in live['per_query']}
    assert len(live['per_query']) == len(selected) == len(scores) == 26
    weights_sha = file_sha(args.model/'model.safetensors')
    tokenizer_sha = file_sha(args.model/'tokenizer.json')
    assert weights_sha == '5518577ec411e854485f0424a67dd93729a17c1f9f500200f4ce3438ee3477e1'
    assert tokenizer_sha == 'be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506'
    counts = {identity(r):r['tokens_by_stage']['pointwise_yuanbao'] for r in load(public/'official_llm_path_cost_20261203.json')['per_query']}
    expected_tokens = sum(counts[identity(row)] for row in selected)
    assert live['inference']['prompts'] == 1560 and live['inference']['tokens'] == expected_tokens
    results = []
    for row in selected:
        key = identity(row)
        docs = row['docs']
        historical, current = row['yuanbao'], scores[key]
        assert list(current) == list(historical) == docs
        before = select_evidence_pool(docs,row['reference'],(row['pointwise_8b'],historical),2)
        after = select_evidence_pool(docs,row['reference'],(row['pointwise_8b'],current),2)
        assert set(before) == row['observations'].keys()
        eligible = set(before) == set(after)
        errors = [abs(historical[d]-current[d]) for d in docs]
        before_top = predict(row)
        after_top = predict(row|dict(yuanbao=current)) if eligible else None
        results.append(dict(domain=key[0], qid=key[1], changed_logits=sum(e!=0 for e in errors),
                            max_abs_logit_error=max(errors), mean_abs_logit_error=sum(errors)/len(errors),
                            same_evidence_members=eligible,same_evidence_order=before==after,
                            new_evidence=[d for d in after if d not in before],
                            same_final_top10=None if not eligible else before_top==after_top))
    result = dict(rows=results, prompts=1560, tokens=expected_tokens, archive_tokens_checked=True,
                  changed_logits=sum(r['changed_logits'] for r in results),
                  max_abs_logit_error=max(r['max_abs_logit_error'] for r in results),
                  mean_abs_logit_error=sum(r['mean_abs_logit_error'] for r in results)/len(results),
                  exact_evidence_members=sum(r['same_evidence_members'] for r in results),
                  exact_evidence_order=sum(r['same_evidence_order'] for r in results),
                  exact_final_top10=sum(r['same_final_top10'] is True for r in results),
                  changed_final_top10=sum(r['same_final_top10'] is False for r in results),
                  live_cost=live['inference'], model_revision=live['model_revision'], scores_sha256=file_sha(args.live),
                  weights_sha256=weights_sha, tokenizer_sha256=tokenizer_sha)
    write_checkpoint(args.output,result)
    print({key:value for key,value in result.items() if key!='rows'},flush=True)


if __name__ == '__main__':
    main()
