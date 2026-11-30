"""Generate the multi-seed protection/fusion report from archived result JSONs."""

import argparse
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    source = args.root/'results/analysis'
    def load(name):
        return json.loads((source/name).read_text(encoding='utf-8'))
    stability = load('query_protection_stability_20261130.json')
    fusion = load('query_protection_fusion_20261130.json')
    costs = load('query_protection_cost_audit_20261130.json')
    boundary = load('query_probability_boundary_20261130.json')
    lines = []
    def prose(value):
        lines.extend([value.strip(), ''])
    def table(headers, rows):
        lines.append('| '+' | '.join(headers)+' |')
        lines.append('| '+' | '.join('---' for _ in headers)+' |')
        lines.extend('| '+' | '.join(map(str, row))+' |' for row in rows)
        lines.append('')
    def number(value):
        return f'{value:.6f}'
    def interval(effect):
        return '['+', '.join(f'{v:+.6f}' for v in effect['joint_seed_source_ci95'])+']'
    names = {'450': 'RETECO 450 / 13 domains', '242': 'RETECO 242 / 13 domains',
             '191': 'RETECO 191 / 8 domains', 'musique': 'Fresh MuSiQue / 96',
             'multihop_news': 'Fresh temporal news / 32'}
    models = ('pooled', 'positive_guard', 'kl_guard')
    prose('# Three-seed evidence protection and fixed-CE integration — 2026-11-30')
    prose('Three seeds confirm that preserving previously attained evidence improves native Recall@100 and fresh MuSiQue retrieval relative to ordinary query adaptation. The final fixed-CE pipeline recovers much of the ordinary-adaptation loss on MuSiQue. KL preservation is a strong control, with the highest first-stage external means. The contribution supported by this round is a reproducible adaptation/availability/fusion tradeoff and an effective protection family; the strongest overall RETECO competition reference remains **0.40674178096988606**.')
    prose('## Protocol and assessment roles')
    prose('[The registered protocol](QUERY_PROTECTION_STABILITY_PROTOCOL_20261130.md) was committed as `3fddd3b4ffe7b245cf4d4eaa178a4303723e040b` before confirmation inference. All three objectives use eight epochs, the same 131,072-parameter query adapter, fixed document vectors, original official RETECO supervision, and seeds 431/432/433. The three objectives share initialization, updates and token/padding budgets within each seed. Seed 431 reuses nine original checkpoints after manifest/hash validation and adds zero training updates. Seeds 432/433 add eighteen fits, bringing the recent programme from 36 to 54 newly trained models. The 27 assessed checkpoints include the nine historical reuses.')
    prose('All native query encodings exclude the complete target domain group from adaptation: two predetermined alternating domain groups fit on 221 or 229 original questions. Native panels were already assessed in preceding research rounds; this round checks stability on them. The transfer adapter fits all original 450 questions, without external question/answer labels. The external collection retains 21,100 Wikipedia passages for MuSiQue and 609 articles for temporal news, with author-provided support labels. These are fixed source-support retrieval collections, not published whole-benchmark leaderboard scores. The 191-question historical panel covers eight domains; 242 and 450 cover thirteen. No official-dev or test evaluation was performed in this round.')
    prose('Fresh confirmation uses 32 MuSiQue questions per hop stratum after 352 previously reserved hash positions, plus 32 temporal-news questions at positions 232–263. A pre-inference normalized-text check found one MuSiQue repeat, `2hop__64175_90973`; the deterministic forward scan skipped it and retained 32 unique questions per hop. The manifest, skipped IDs and final positions are archived in the cost audit. All arms were predicted and frozen before the fresh block was graded. The four recent independent blocks total 384 MuSiQue and 128 temporal-news questions. Their assessment roles and baselines remain separate.')
    prose('Metrics average the observed RETECO domains equally or the three MuSiQue hop strata equally; news uses its temporal stratum. Seed averages describe single-model runs, not a deployed three-model ensemble. Intervals use 10,000 paired bootstrap draws: resample seeds globally, then question-source clusters within each fixed domain/stratum, retaining query weighting for differently sized clusters. Three seed observations of the same question are never treated as independent questions. Intervals are pointwise 95% intervals; all declared contrasts and their signs are retained, without a family-wise multiplicity claim. The JSON includes seed standard deviations, conditional source-only intervals and per-domain/hop effects.')
    prose('## Retrieval components: all means')
    rows = []
    for panel, title in names.items():
        scores = stability['panels'][panel]['scores']
        for arm in ('frozen', *models):
            rows.append([title, arm, *[number(scores[m][arm]['mean']) for m in ('ndcg10', 'recall100', 'recall1000')],
                         number(scores['step100'][arm]['mean']) if panel.isdigit() else '—'])
    table(['Panel', 'Objective', 'nDCG@10', 'Recall@100', 'Recall@1000', 'Step coverage@100'], rows)
    prose('## Registered paired effects and strong controls')
    rows = []
    for panel in ('242', '191', 'musique', 'multihop_news'):
        for metric in ('ndcg10', 'recall100'):
            for comparison in ('positive_guard_vs_pooled', 'positive_guard_vs_kl_guard', 'kl_guard_vs_pooled'):
                e = stability['panels'][panel]['effects'][metric][comparison]
                rows.append([names[panel], metric, comparison, f"{e['point']:+.6f}",
                             ', '.join(f'{v:+.6f}' for v in e['per_seed']), interval(e)])
    table(['Panel', 'Metric', 'Contrast', 'Mean delta', 'Seed 431 / 432 / 433', 'Joint 95% interval'], rows)
    prose('Positive protection improves 242-panel Recall@100 in every seed. On fresh MuSiQue, it improves both nDCG and Recall@100 over ordinary adaptation in all three seeds, with joint intervals above zero. KL protection also improves these MuSiQue metrics and has higher first-stage means than the positive guard. The positive-versus-KL intervals and all news outcomes are displayed directly above. Thus the observed benefit belongs to preservation rather than a demonstrated unique advantage of the aggregate-positive target. The original step-specific promotion gate remains failed and is not reopened by these comparisons.')
    prose('### Every individual seed')
    rows = []
    for panel, title in names.items():
        for arm in models:
            metrics = stability['panels'][panel]['scores']
            for seed in ('431', '432', '433'):
                rows.append([title, arm, seed, number(metrics['ndcg10'][arm]['per_seed'][seed]),
                             number(metrics['recall100'][arm]['per_seed'][seed])])
    table(['Panel', 'Objective', 'Seed', 'nDCG@10', 'Recall@100'], rows)
    prose('## Final ranking: fixed-CE candidate/scoring factorial')
    prose('The exact frozen paper pipeline reranks 100 candidates with the original task-tuned BGE checkpoint. Query handling is title mode with a 256-word/256-token query cap; document windows contain 250 words at stride 192, pair length at most 510 tokens, maximum window-logit pooling, FP16, batch 32. Final fusion is equal-weight within-query z-normalized dense and CE scores on the chosen 100 candidates. The CE is unchanged and its shared score for each query/document is reused across all relevant arms. The current 0.40674 competition system has additional evidence/rank-agreement stages; that system is outside this factorial.')
    prose('The four cells cross frozen/adapted candidate membership and frozen/adapted dense scoring. `score_only` keeps frozen candidates and changes dense scores; `candidate_only` changes membership and keeps frozen dense scoring; `joint` changes both. The two diagnostic off-diagonal cells require two query encodings at deployment; `joint` and the frozen reference require one. Each arm reranks 100 documents, with actual window counts varying with document length. The union cache is shared research execution and is never counted as one deployed arm’s budget. Candidate and scoring effects can interact, so their deltas are not additive.')
    rows = []
    for dataset in ('musique', 'multihop_news'):
        p = fusion['panels'][dataset]
        rows.append([names[dataset], 'frozen', number(p['ndcg10']['frozen_ce']), *[number(p['ndcg10']['frozen_fused'])]*3])
        for model in models:
            values = [sum(p['ndcg10'][f'{model}_s{s}_{cell}'] for s in (431,432,433))/3
                      for cell in ('ce', 'score_only', 'candidate_only', 'joint')]
            rows.append([names[dataset], model, *map(number, values)])
    table(['Panel', 'Objective', 'CE only', 'Scores only', 'Candidates only', 'Joint'], rows)
    rows = []
    for dataset in ('musique', 'multihop_news'):
        for model in models:
            for cell in ('ce', 'score_only', 'candidate_only', 'joint'):
                e = fusion['panels'][dataset]['effects'][model+'_'+cell+'_vs_frozen']
                rows.append([names[dataset], model, cell, f"{e['point']:+.6f}",
                             ', '.join(f'{v:+.6f}' for v in e['per_seed']), interval(e)])
    table(['Panel', 'Objective', 'Cell', 'Delta from matching frozen reference', 'Seed deltas', 'Joint 95% interval'], rows)
    prose('CE-only deltas use the frozen CE-only reference; all fusion cells use frozen equal-z fusion. The following paired comparisons use the same cell for both training objectives.')
    rows = []
    for dataset in ('musique', 'multihop_news'):
        for other in ('pooled', 'kl_guard'):
            e = fusion['panels'][dataset]['effects']['positive_guard_joint_vs_'+other]
            rows.append([names[dataset], 'positive_guard vs '+other, f"{e['point']:+.6f}",
                         ', '.join(f'{v:+.6f}' for v in e['per_seed']), interval(e)])
    table(['Panel', 'Joint contrast', 'Mean delta', 'Seed deltas', 'Joint 95% interval'], rows)
    pooled = fusion['panels']['musique']['effects']['pooled_joint_vs_frozen']['point']
    protected = fusion['panels']['musique']['effects']['positive_guard_joint_vs_frozen']['point']
    prose(f'On MuSiQue, positive protection recovers {(pooled-protected)/pooled:.1%} of the ordinary-adaptation fusion loss, with a paired +0.010800 gain over pooled training. Its joint score remains 0.005647 below the frozen pipeline. Its CE-only score improves by +0.008810 while fusion declines: the original standalone-versus-fused mismatch now recurs on independent data across three seeds. Temporal-news joint fusion has positive mean deltas for all three objectives, with broad joint intervals. The next method target is transferring retained evidence and improved component ordering into final fusion gains; this round does not replace the official competition reference.')
    prose('![Three-seed component effects](../results/analysis/query_seed_stability_20261130.svg)')
    prose('![Fixed-CE candidate/scoring factorial](../results/analysis/query_fusion_factorial_20261130.svg)')
    prose('## Measured inference cost')
    prose('There are zero generative model/API calls and zero generated tokens. “Input/Prompt tokens” below means actual encoder input tokens, including the query repeated across CE windows. A logical model input, a document, and a batched forward execution are different counts. All deployed joint arms encode the query once and rerank 100 documents. Exact logical counts for every seed and factorial cell are in the fusion JSON; actual uncached timing is measured for the frozen arm and representative positive-guard seed 431. Other cells are not assigned measured latency.')
    rows = []
    for arm, p in costs['measured_deployed_arms'].items():
        for dataset, v in p['by_dataset'].items():
            rows.append([arm, names[dataset], '1', '100', f"{v['ce_window_model_inputs_per_query']:.2f}",
                         f"{v['ce_forward_batches_per_query']:.2f}", f"{v['ce_input_tokens_per_query']:.0f}",
                         f"{v['ce_padded_tokens_per_query']:.0f}", f"{v['ce_scoring_seconds_per_query']:.3f}",
                         f"{v['ce_queries_per_second']:.3f}"])
    table(['Measured arm', 'Collection', 'Query inputs/q', 'CE docs/q', 'CE window inputs/q', 'CE forward batches/q',
           'CE input tokens/q', 'CE padded tokens/q', 'CE scoring seconds/q', 'CE queries/s'], rows)
    prose('Long news articles require many windows: 100 documents are about 1,336–1,374 model inputs on this cohort, compared with about 107–108 on MuSiQue. This explains the substantial cost difference despite the equal document budget. Query encoding adds 44.42 actual tokens per question (58.63 padded), and eight batch forwards across 128 questions. The separate frozen-only encoding pass starts a fresh process, while adapted transfer follows native encoding. Their 0.5625/0.1367-second observed batch times have different warm-up histories, so they carry no adapter-speedup interpretation.')
    rows = []
    for arm, p in costs['measured_deployed_arms'].items():
        v = p['combined']
        rows.append([arm, f"{v['compute_seconds_per_query_amortized']:.4f}",
                     f"{v['sequential_pipeline_queries_per_second']:.4f}",
                     f"{v['gpu_3090_compute_hours_per_1000']:.6f}",
                     f"{v['gpu_4060_search_hours_per_1000']:.8f}",
                     f"{v['query_peak_allocated_mib']:.1f}", f"{v['ce_peak_allocated_mib']:.1f}"])
    table(['Measured arm, 96:32 mixture', 'Compute sec/q', 'Queries/s', 'RTX3090 GPU-h/1000q',
           'RTX4060 search GPU-h/1000q', 'Query peak MiB', 'CE peak MiB'], rows)
    prose('Compute time combines measured batched query encoding, local vector search and sequential per-question CE scoring, with model loading/preparation excluded. It is an amortized pipeline measurement, not a simultaneous online single-request benchmark. Baseline and guarded CE jobs including loading/preparation take 236.30 and 230.59 seconds for 128 questions. CUDA tensor peaks are shown above; CE reserved allocation peaks at 2,682/2,686 MiB. CUDA context is additional. Encoder/CE stages were loaded separately; the table is not a claim about simultaneous resident memory. Search runs on RTX 4060 Laptop, encoder/CE on RTX 3090. Index construction is reused and excluded from inference cost.')
    prose('At actual hourly rates P3090 and P4060, the 1,000-question measured compute costs are **0.488272 × P3090 + 0.00018546 × P4060** for frozen, and **0.475716 × P3090 + 0.00005843 × P4060** for guarded seed 431. API charge is zero. No currency price is assumed. Cold-start loading/preparation, amortization policy and corpus-specific mixtures should be included when quoting a service price; the raw profiles retain those costs. The small observed time difference reflects candidate lengths and timing conditions rather than a demonstrated model acceleration.')
    rows = [[seed, str(v['new_fits']), f"{v['new_training_seconds']:.3f}", f"{v['peak_allocated_mib']:.2f}"]
            for seed,v in costs['training'].items()]
    table(['Seed', 'New fits', 'New training seconds', 'Peak training tensor MiB'], rows)
    total = sum(v['new_training_seconds'] for v in costs['training'].values())
    prose(f'The eighteen new fits use {total:.3f} measured training seconds ({total/3600:.6f} RTX3090 GPU-hours). Shared CE research execution uses 224.43 seconds for baseline plus 66.94 seconds for additional union documents, rather than rerunning the same document for every factorial arm. The representative uncached timing adds 219.07 seconds and is reported separately. Canonical verification scores 200 documents / 1,535 windows on two questions; encoder timing/precision checks and the full training/encoding/search metadata remain in the audit. These verification passes are research expense, not deployed calls.')
    prose('## Implementation and numerical checks')
    prose('All seed-source frozen vectors are bitwise equal. Re-encoding all 1,011 questions with the original BF16 batching reproduces the frozen vector bank bitwise. Encoding just the 128 external questions changes padding/batching and yields maximum coordinate error 0.00045434, mean cosine distance 4.94e-7; that pass supplies timing only. Every primary ranking retains the original locked vectors.')
    prose('Server/local JSONL byte formatting differs, but the loaded IDs/texts match exactly under the same corpus loader (21,100/609 documents; sorted-content hashes in the audit). The original canonical reranking script matches the shared CE scorer on 100 documents from each collection, with maximum logit difference 5e-7 due to six-decimal TREC formatting. Uncached seed-431 timing changes FP16 packing: its maximum logit difference from the shared cache is 0.01171875, mean 0.000286. Replaying these timing logits reproduces the exact original top-ten order on **all 128 questions**. Primary results still use the locked cache.')
    prose('## Probability versus actual candidate-boundary diagnostic')
    prose('This exploratory post-assessment audit uses the original fixed 128-document fitting pools with whole-domain-excluded query vectors, not a new confirmation block. It checks whether increased probability for an annotated evidence step coincides with losing its actual complete-corpus top-100 support. It includes all 405 annotated questions / 944 usable steps represented in those fixed pools. Thresholds are 1e-6 for a positive log-mass change and 0.05 for the substantial-change count. No parameters or models are selected from this diagnostic.')
    rows = []
    for model, seeds in boundary['models'].items():
        for seed, v in seeds.items():
            c = v['counts']
            rows.append([model, seed, c['annotated_steps'], c['lost'], c['gained'], c['mass_up_and_lost'], c['mass_up_005_and_lost']])
    table(['Objective', 'Seed', 'Steps', 'Lose top100 support', 'Gain top100 support', 'Mass rises but support lost', 'Increase ≥0.05 and support lost'], rows)
    prose('The probability-up/top-100-loss case occurs in one of 944 protected steps per seed, versus two to three under ordinary adaptation. It is a concrete counterexample to treating a soft probability floor as a hard retrieval guarantee, but its observed frequency makes it a lower-priority explanation for this experiment. The next priority is the repeatedly observed component-to-fusion mismatch, with simple KL protection retained as a strong comparator.')
    prose('## Research decision and next controlled comparison')
    prose('Keep the official 0.40674 reference fixed. Carry the preservation family forward as a component improvement, with both positive and KL controls. Concentrate the next training comparison on the final dense+CE decision: ordinary query training, KL-protected query training, and a correction trained against the final fused ordering under the same complete candidate statistics. Maintain domain/source exclusions, a predetermined training budget, a fixed CE and at least three seeds. Calibration-only and unchanged-candidate controls must separate score-scale recovery from learned error correction. Freeze predictions on any new confirmation block before grading; these assessed blocks become research data for future decisions.')
    prose('The previous [fusion-aware CE experiment](FUSION_AWARE_RANKING_20261125.md) trained a different reranker and stayed near its frozen reference. This follow-up hypothesis concerns query adaptation with a fixed index and fixed CE. “Fusion-aware learning” itself has prior work: [HLATR](https://arxiv.org/abs/2205.10569) combines retrieval/reranking features. Current query-side adaptation also has close precedents: [ERA, revised August 2026](https://arxiv.org/abs/2604.03403) aligns then adapts query representations without reindexing; [DEPT, August 2026](https://arxiv.org/abs/2608.17632) preserves document embeddings during unified expansion/retrieval training. These primary-source abstracts were checked on 2026-11-30. The proposed experiment is a mechanism-driven hypothesis, not an established novel method; its value will be measured against those simpler controls. The additional training comparison has not been launched in this completed round.')
    prose('## Traceability and replay')
    table(['Frozen object', 'SHA256'], [['Query manifest', stability['query_sha256']],
          ['Retrieval prediction rows', stability['rank_sha256']], ['Fusion prediction rows', fusion['rank_sha256']],
          ['CE score rows', fusion['ce_row_sha256']], ['CE weights', fusion['model_sha256']]])
    prose('Public artifacts: `results/analysis/query_protection_stability_20261130.json`, `query_protection_fusion_20261130.json`, `query_protection_cost_audit_20261130.json`, and `query_probability_boundary_20261130.json`. Raw corpora, private text-bearing inputs, vector banks, checkpoints and compressed prediction matrices remain under the separate local experiment directory. All older records and the failed initial empty preparation directory remain intact. The main paper snapshot is described in [the version note](PAPER_VERSION_NOTE_20261130.md); this report is a new research record rather than a revised paper score.')
    prose('The complete command sequence is appended to [REPRODUCE](REPRODUCE.md). After obtaining original corpora/checkpoints and rebuilding the reserved manifests, train or reuse the three seeds, merge vector banks, freeze retrieval and CE factorial ranks, then grade. The cost and plot/report scripts reconstruct the public summaries from those artifacts. `check_claims.py` also covers the registered new headline numbers, separately from the older paper claims.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('\n'.join(lines), encoding='utf-8')
    print('Generated', args.output, 'from four archived JSONs')


if __name__ == '__main__':
    main()
