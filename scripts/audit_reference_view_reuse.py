"""Replay identical-token reuse between the two 4B evidence views on archived inputs."""
import argparse
from collections import Counter
from pathlib import Path
import time

from transformers import AutoTokenizer

from audit_official_consensus_compute import archived, identity, load, sha
from audit_rejected_swap_evidence import read_documents
from benchmark_pairwise_replacement_v2 import terms
from conditional_residual_retrieval import save
from eval_evidence_reasoner import select_evidence_pool
from lib_reteco import read_trec_run
from predict_maintained_consensus import archived_dev, compute_reference, predict
from score_specialist_shortlists import PREFIX, SUFFIX, TEMPORAL_INSTRUCT, evidence


def audit(root, repo):
    start = time.perf_counter()
    work = root / 'experiments/official-inference-cost-20261203'
    public = repo / 'results/analysis'
    model = load(public / 'maintained_reference_model_20261203.json')
    heads = archived_dev(public)
    queries = {identity(r): r['query'] for r in load(work / 'evidence-reasoner-dev.json')['queries']}
    tokenizer_dir = work / 'pointwise-tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    wrapper = sum(len(tokenizer.encode(s, add_special_tokens=False)) for s in (PREFIX, SUFFIX))
    archives, hashes, recorded_tokens = {}, {}, {}
    for mode in ('temporal', 'dispersed'):
        path = public / f'rerank_headroom_{mode}_scores_20261125.tar.gz'
        parts = list(archived(path).values())
        assert all(p['model'] == 'Qwen3-Reranker-4B' and p['instruction'] == TEMPORAL_INSTRUCT
                   and p['evidence_mode'] == mode for p in parts)
        archives[mode] = {identity(r): r['scores'] for p in parts for r in p['per_query']}
        assert archives[mode].keys() == queries.keys()
        hashes[path.name] = sha(path)
        recorded_tokens[mode] = sum(p['inference']['tokens'] for p in parts)
    rows = []
    totals = Counter()
    for domain in sorted({r['domain'] for r in heads}):
        group = [r for r in heads if r['domain'] == domain]
        corpus = read_documents(root / f'data/track1_tempo/{domain}/documents.jsonl',
                                {d for r in group for d in r['docs'][:30]})
        published = read_trec_run(repo / f'runs/maintained_consensus_dev/{domain}.trec')
        for r in group:
            key = identity(r)
            docs = r['docs'][:30]
            views = {mode: mapping[key] for mode, mapping in archives.items()}
            assert compute_reference(docs, views, model) == r['reference']
            query = queries[key]
            vocab = terms(query)
            prefix = f'<Instruct>: {TEMPORAL_INSTRUCT}\n<Query>: {query}\n<Document>: '
            inputs = {mode: tokenizer([prefix + evidence(corpus[d], vocab, mode) for d in docs],
                                      add_special_tokens=False)['input_ids'] for mode in archives}
            counts = Counter()
            shared_logits = views['dispersed'].copy()
            drift = []
            for i, doc in enumerate(docs):
                for mode in archives:
                    length = wrapper + len(inputs[mode][i])
                    assert length <= 4096
                    counts[mode] += length
                if inputs['temporal'][i] == inputs['dispersed'][i]:
                    counts['saved_prompts'] += 1
                    counts['saved_tokens'] += wrapper + len(inputs['dispersed'][i])
                    drift.append(abs(views['temporal'][doc] - shared_logits[doc]))
                    shared_logits[doc] = views['temporal'][doc]
            current = compute_reference(docs, dict(temporal=views['temporal'], dispersed=shared_logits), model)
            counts['equal_reference'] = int(current == r['reference'])
            counts['unequal_reused_logits'] = sum(v != 0 for v in drift)
            counts['same_evidence_pool'] = int(set(select_evidence_pool(r['docs'], current,
                [r['pointwise_8b'], r['yuanbao']], 2)) == r['observations'].keys())
            if counts['same_evidence_pool']:
                actual = predict(r | {'reference': current})
                expected = [d for _, _, d in published[r['qid']]]
                counts['equal_output'] = int(actual == expected)
            totals.update(counts)
            rows.append(dict(domain=domain, qid=r['qid'], counts=dict(counts), max_logit_drift=max(drift, default=0.)))
    assert len(rows) == 519 and all(totals[k] == v for k, v in recorded_tokens.items())
    return dict(scope='Exact same-query model-facing token IDs in the archived 4B reference pair; use the single-excerpt score on a hit',
                policy='Pairwise reuse within the same document; independent archived scores on misses; original batch logits held fixed',
                rows=rows, totals=dict(totals), benchmark_queries=519, archived_prompts=519*60,
                archived_tokens=sum(recorded_tokens.values()), archived_scores_sha256=hashes,
                reference_model_sha256=sha(public / 'maintained_reference_model_20261203.json'),
                tokenizer_sha256=sha(tokenizer_dir / 'tokenizer.json'), replay_wall_seconds=time.perf_counter()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('D:/RETECO'))
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = audit(args.root, args.repo)
    save(args.repo / 'results/analysis/reference_view_reuse_20261203.json.gz', result)
    print(result['totals'], flush=True)
