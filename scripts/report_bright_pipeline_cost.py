"""Aggregate logged index, shared-experiment and logical-arm BRIGHT costs.

No relevance fields are accessed. Logged committed work is distinguished from
unmeasured failed-process overhead and from the single-question timing sample.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from conditional_residual_retrieval import load
from prepare_bright_full_pipeline import DOMAINS
from score_query_fusion_ce import digest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, default=Path('D:/RETECO/experiments/bright-full-pipeline-20261202'))
    cli.add_argument('--output', type=Path, required=True)
    a = cli.parse_args()
    public = Path(__file__).resolve().parents[1]/'results/analysis'
    per_collection = {}
    index_gpu = defaultdict(lambda: defaultdict(float))
    ce_gpu = defaultdict(lambda: defaultdict(float))
    logical = defaultdict(lambda: defaultdict(float))
    unique_vector_blobs = {}
    logical_vector_bytes = 0
    shared_seconds = 0.
    for domain in DOMAINS:
        folder = a.work/domain
        ranks = load(public/f'bright_full_pipeline_{domain}_rankings_20261202.json.gz')
        assert ranks['no_gold_read'] and ranks['sha256'] == digest(ranks['rows'])
        profile = json.loads((folder/'document-profile.json').read_text())
        earlier = defaultdict(float)
        for session in profile.get('prior_sessions', []):
            cumulative = session['cumulative_cost_at_checkpoint']
            for key in ('model_inputs','input_tokens','padded_tokens','forward_batches','scoring_seconds'):
                delta = cumulative[key]-earlier[key]
                assert delta >= -1e-8
                index_gpu[session['gpu']][key] += delta
            earlier.update(cumulative)
        for key in ('model_inputs','input_tokens','padded_tokens','forward_batches','scoring_seconds'):
            delta = profile['cost'][key]-earlier[key]
            assert delta >= -1e-8
            index_gpu[profile['gpu']][key] += delta
        size = (folder/'documents.npy').stat().st_size
        logical_vector_bytes += size
        unique_vector_blobs[profile['embedding_sha256']] = size
        retrieval = load(folder/'retrieval.json.gz')
        assert retrieval['sha256'] == ranks['retrieval_sha256'] == digest(retrieval['rows'])
        phases = json.loads((folder/'scorer-phases.json').read_text())
        shared_seconds += sum(p['scorer_process_seconds'] for p in phases)
        for arm, bank in ranks['shared_cost'].items():
            for key in ('model_inputs','input_tokens','padded_tokens','forward_batches','scoring_seconds','total_seconds'):
                ce_gpu[bank['gpu']][key] += bank[key]
            ce_gpu[bank['gpu']]['peak_allocated_mib'] = max(ce_gpu[bank['gpu']]['peak_allocated_mib'], bank['peak_allocated_mib'])
        for row in ranks['rows']:
            for cell, cost in row['logical_cost'].items():
                logical[cell]['questions'] += 1
                logical[cell]['ce_model_inputs'] += cost['model_inputs']
                logical[cell]['ce_input_tokens'] += cost['input_tokens']
                logical[cell]['single_question_ce_forward_batches_at32'] += int(np.ceil(cost['model_inputs']/32))
        per_collection[domain] = dict(questions=len(ranks['rows']),document_rows=profile['completed'],
            index_logged_cost=profile['cost'],index_gpu=profile['gpu'],index_prior_sessions=profile.get('prior_sessions',[]),
            index_reused_from=profile.get('reused_embedding_from'),shared_ce_cost=ranks['shared_cost'],
            both_query_encoders_search_seconds=retrieval['search_seconds'],scorer_process_phases=phases)
    assert sum(v['questions'] for v in per_collection.values()) == 1384
    query = json.loads((a.work/'query-encoder/summary.json').read_text())
    for cell, total in logical.items():
        count = total['questions']
        encoder = cell.split('/')[0]
        total['mean_ce_model_inputs'] = total['ce_model_inputs']/count
        total['mean_model_input_sequences_including_query'] = 1+total['mean_ce_model_inputs']
        total['mean_model_forward_batches_single_question_recipe'] = 1+total['single_question_ce_forward_batches_at32']/count
        total['mean_input_tokens_including_query'] = (total['ce_input_tokens']+query['query_profiles'][encoder]['input_tokens'])/count
    for group in (index_gpu, ce_gpu):
        for cost in group.values():
            cost['logged_neural_gpu_stage_hours'] = cost['scoring_seconds']/3600
    result = dict(scope='Independent BRIGHT four-cell core pipeline; not the maintained RETECO multi-judge system',
        questions=1384,collection_count=12,document_rows=sum(v['document_rows'] for v in per_collection.values()),
        logical_embedding_cache_bytes=logical_vector_bytes,distinct_embedding_content_bytes=sum(unique_vector_blobs.values()),
        index_logged_cost_by_gpu=dict(index_gpu),shared_ce_logged_cost_by_gpu=dict(ce_gpu),
        query_encoding_gpu=query['gpu'],query_profiles=query['query_profiles'],query_setup_seconds=query['setup_seconds'],
        actual_shared_scorer_process_seconds=shared_seconds,logical_single_cell_counts=dict(logical),per_collection=per_collection,
        calls='One query input plus the reported CE window inputs per cell. GPU forward batches differ from model-input sequences. No API requests or generation.',
        accounting='One-time document encoding is separate from online query/search/CE. Cumulative checkpoint counters are split across actual GPU sessions. Byte-identical corpus reuse costs zero new model inputs. Failed/uncommitted work and transport/setup not present in counters are disclosed, not asserted zero.',
        known_unmeasured_overhead=['Initial server encoder startup failure before the first committed batch',
                                  'Uncommitted work after the last server checkpoint before migration',
                                  'Uncommitted work in the local stackoverflow CUDA illegal-memory-access failure'],
        latency='Shared union-bank time is actual research computation, not latency of a single100-candidate arm. See the separately locked24-question single-query benchmark.',
        paid_api_requests=0,generated_tokens=0,
        monetary_cost='API charge0. GPU money = measured GPU-stage hours * explicitly supplied device tariff; no tariff has been invented.')
    benchmark = public/'bright_single_query_cost_20261202.json'
    if benchmark.exists():
        result['single_query_stage_benchmark'] = json.loads(benchmark.read_text())
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Full BRIGHT logged cost accounting saved',a.output)


if __name__ == '__main__':
    main()
