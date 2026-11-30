"""Rebuild the matched query-coverage report and figures from public artifacts."""

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_query_seed_stability import save_figure


ROOT = Path(__file__).resolve().parents[1]
CASES = ('small_e8', 'small_e24', 'large_e8', 'large_e24')
LABELS = {'frozen': 'Frozen', 'small_e8': '450 / 1x', 'small_e24': '450 / 3x',
          'large_e8': '1,210 / 1x', 'large_e24': '1,210 / 3x'}
FILES = {
    'development': ('coverage-summary.json', 'query_coverage_development_20261130.json'),
    'confirmation': ('confirmation/coverage-summary.json', 'query_coverage_confirmation_20261130.json'),
    'fusion_development': ('fusion-summary.json', 'query_coverage_fusion_development_20261130.json'),
    'fusion_confirmation': ('confirmation/fusion-summary.json', 'query_coverage_fusion_confirmation_20261130.json'),
    'cost': ('cost-audit-v2.json', 'query_coverage_cost_20261130.json'),
    'legacy': ('legacy-vector-audit.json', 'query_coverage_legacy_replay_20261130.json'),
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def interval(effect):
    low, high = effect['joint_seed_source_ci95']
    return f"{effect['point']:+.6f} [{low:+.6f}, {high:+.6f}]"


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                       '| ' + ' | '.join('---' for _ in headers) + ' |',
                       *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def robustness(development):
    result = {}
    for panel in ('450', '242', '191'):
        result[panel] = {}
        for metric in ('ndcg10', 'recall100', 'step100'):
            result[panel][metric] = {}
            for contrast in ('large_e8_vs_small_e8', 'large_e24_vs_small_e24', 'data_by_budget_interaction'):
                effect = development['panels'][panel]['effects'][metric][contrast]
                domains = effect['per_domain_or_hop']
                assert np.isclose(np.mean(list(domains.values())), effect['point'])
                remaining = {d: float(np.mean([v for k, v in domains.items() if k != d])) for d in domains}
                result[panel][metric][contrast] = {
                    'point': effect['point'], 'per_domain': domains,
                    'positive_domains': sum(v > 1e-12 for v in domains.values()),
                    'negative_domains': sum(v < -1e-12 for v in domains.values()),
                    'unchanged_domains': sum(abs(v) <= 1e-12 for v in domains.values()),
                    'leave_one_domain_out': remaining,
                    'leave_one_domain_min': min(remaining.values()),
                    'leave_one_domain_max': max(remaining.values()),
                }
    return {'panels': result, 'role': 'Descriptive sensitivity of fixed-domain macro means; no new model selection or interval claim.'}


def figures(data, output):
    output.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams['svg.hashsalt'] = 'RETECO-query-coverage-20261130'
    panels = [(data['development'], '242', 'RETECO 242 / 13 domains'),
              (data['development'], '191', 'RETECO 191 / 8 domains'),
              (data['confirmation'], 'musique', 'Fresh MuSiQue 48'),
              (data['confirmation'], 'multihop_news', 'Fresh temporal news 32')]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (source, name, title) in zip(axes.flat, panels):
        scores = source['panels'][name]['scores']
        for size, color in (('small', '#0072B2'), ('large', '#D55E00')):
            x = [scores['recall100'][f'{size}_e{e}']['mean'] for e in (8, 24)]
            y = [scores['ndcg10'][f'{size}_e{e}']['mean'] for e in (8, 24)]
            ax.plot(x, y, c=color, lw=1.2, label='450 questions' if size == 'small' else '1,210 questions')
            for a, b, marker, label in zip(x, y, ('o', 's'), ('1x', '3x')):
                ax.scatter(a, b, marker=marker, color=color, s=45, zorder=3)
                ax.annotate(label, (a, b), xytext=(5, 5 if size == 'small' else -13), textcoords='offset points', fontsize=8)
        ax.scatter(scores['recall100']['frozen']['mean'], scores['ndcg10']['frozen']['mean'],
                   marker='x', c='#555555', s=45, label='Frozen')
        ax.set(title=title, xlabel='Recall@100', ylabel='nDCG@10')
        ax.grid(alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.margins(.15)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    fig.suptitle('Data coverage versus update budget: three-seed means\nCircle: 1x updates; square: 3x updates; fixed document vectors', fontsize=11)
    for ext in ('png', 'svg'):
        save_figure(fig, output / f'query_coverage_frontier_20261130.{ext}')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (source, name, title) in zip(axes.flat, panels):
        ax.axhline(0, c='#666666', ls='--', lw=.8)
        for epoch, offset, color in ((8, -.1, '#0072B2'), (24, .1, '#D55E00')):
            values = [source['panels'][name]['effects'][m][f'large_e{epoch}_vs_small_e{epoch}']
                      for m in ('ndcg10', 'recall100')]
            points = np.array([e['point'] for e in values])
            ci = np.array([e['joint_seed_source_ci95'] for e in values])
            ax.errorbar(np.arange(2) + offset, points,
                        yerr=np.maximum(0, np.stack((points-ci[:, 0], ci[:, 1]-points))),
                        marker='o', c=color, capsize=4, ls='none', label=f'{1 if epoch == 8 else 3}x updates')
        ax.set_xticks([0, 1], ['nDCG@10', 'Recall@100'])
        ax.set(title=title, ylabel='1,210 minus 450 questions')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Paired data-coverage effects under matched updates\nPointwise joint seed/source-cluster 95% intervals; all registered budgets shown', fontsize=11)
    for ext in ('png', 'svg'):
        save_figure(fig, output / f'query_coverage_effects_20261130.{ext}')
    plt.close(fig)


def report(data, audit):
    dev, fresh = data['development'], data['confirmation']
    fd, ff, cost = (data[k] for k in ('fusion_development', 'fusion_confirmation', 'cost'))
    parts = [
        '# Official-query coverage under matched training budgets: complete results',
        'The matched 450-to-1,210 comparison is complete: 18 new training trajectories, '
        '36 budget checkpoints, three seeds, and a separately reserved 48+32 transfer block. '
        'The recent programme now totals 90 new fits. Older studies and failed gates remain preserved.',
        '**Finding.** Expanding the official fitting pool while holding domain exposures and '
        'optimizer/query counts fixed improves evidence retention, especially under the longer '
        'training budget. The primary 13-domain Recall@100 gain is +0.013608; the longer-budget '
        'gain is +0.037305. On fresh independent data, the longer-budget contrasts improve '
        'MuSiQue Recall@100 and temporal-news nDCG. Primary extra-data effects on final fusion '
        'are +0.003014 / +0.004491, with intervals spanning zero. This provides a stronger '
        'baseline and an empirically testable budget/coverage interaction for subsequent methods.',
        '## Protocol and scope',
        '[The registered protocol](QUERY_DATA_COVERAGE_PROTOCOL_20261130.md) fixes all cases '
        'before fitting. Original fitting rows, 128-document pools, document vectors, KL recipe, '
        '131,072 LoRA parameters, optimizer and initialization are retained. All 760 additions '
        'come from official RETECO train; external labels are used only for assessment. '
        'One History query needs 131 slots and remains excluded with its reason recorded.',
        'The original 450-row sampler supplies the domain at every training position. The larger '
        'pool cycles through a seeded shuffled queue within that same domain. Updates, query '
        'input counts, group sizes and domain weights match exactly. Tokens and padding are '
        'measured separately because the texts differ. All available larger-pool queries are '
        'seen by the first snapshot. The original 450 cohort was previously curated; the '
        'estimand is replacing that cohort with the specified expanded pool, including its '
        'changed within-domain mix. A random-450 cohort control would address sample-composition '
        'effects in a later study.',
        '**Budget labels:** 1x and 3x mean 8 and 24 reference exposure cycles of the original '
        '450 sampler. They do not mean 8 or 24 full passes over 1,210 questions. The 1x counts '
        'for folds 0/1/transfer are 112/120/232 updates and 1,768/1,832/3,600 query inputs; '
        '3x triples these counts. Each seed fits six trajectories and saves two snapshots per '
        'trajectory. Seeds are 431, 432, 433; reported averages describe individual models '
        'rather than a deployment ensemble.',
        'Native 450 and 242 panels cover 13 domains; historical 191 covers eight. These are '
        'previously assessed diagnostic/development panels, with whole-domain-group exclusion '
        'from query fitting. The fixed CE has its own earlier RETECO training exposure. '
        'The assessed 96 MuSiQue + 32 news questions are development. The primary expanded '
        '1x model passed every registered gate; no seed, budget or coefficient was selected.',
        'Fresh confirmation contains 16 questions per MuSiQue hop (48 total) plus 32 news '
        'questions. Selection excludes previous IDs and normalized query text. The models '
        'were fixed before query selection, and component plus fusion predictions were '
        'publicly hash-locked before their respective grading. The fixed corpora contain '
        '21,100 MuSiQue paragraphs and 609 news articles, with author support labels. '
        'These are support-retrieval collections, separate from full-benchmark leaderboard '
        'scores. Across the recent five confirmation blocks there are 432 MuSiQue and '
        '160 news questions. The MuSiQue four-hop reserve has only four questions after '
        'this scan, which motivates another independent collection for future larger tests.',
        'The maintained competition reference remains **0.40674178096988606**, on official '
        '519-query/13-domain dev. This study adds no official-dev/test assessment. The '
        'external dense+fixed-BGE pipeline below has its own frozen references; it is the '
        'paper pipeline rather than the later evidence/consensus competition stack. The '
        '[manuscript version note](PAPER_VERSION_NOTE_20261130.md) preserves these identities.',
        '## First-stage component results',
        'All scores are equal-domain or fixed-hop means. Step@100 uses the available official '
        'step annotations and its eligible-question denominator; on external collections it '
        'is support-document recall, equal to Recall@100, rather than new step annotations.',
    ]
    for role, source in (('Previously assessed development', dev), ('Fresh confirmation', fresh)):
        rows = []
        for panel, block in source['panels'].items():
            for case in ('frozen', *CASES):
                scores = block['scores']
                rows.append([panel, LABELS[case], block['queries'],
                             f"{scores['ndcg10'][case]['mean']:.6f}",
                             f"{scores['recall100'][case]['mean']:.6f}",
                             f"{scores['recall1000'][case]['mean']:.6f}",
                             f"{scores['step100'][case]['mean']:.6f} ({scores['step100'][case]['queries']} q)"])
        parts.extend([f'### {role}', table(['Panel', 'Pool / updates', 'Q', 'nDCG@10', 'Recall@100', 'Recall@1000', 'Step/support@100'], rows)])
    parts += ['![Data coverage and update-budget frontier](../plots/query_coverage_frontier_20261130.svg)',
              '### Paired data effects and budget interaction',
              'Intervals jointly resample the three global seeds and query-source clusters within '
              'fixed domain/hop strata (10,000 draws). These are pointwise intervals. The '
              'longer budget and interaction were registered secondary contrasts and remain '
              'reported as such; their positive intervals do not replace the primary endpoint.']
    rows = []
    for role, source in (('dev', dev), ('fresh', fresh)):
        for panel in source['panels']:
            if panel == '450':
                continue
            for metric in ('ndcg10', 'recall100'):
                effects = source['panels'][panel]['effects'][metric]
                rows.append([role, panel, metric, interval(effects['large_e8_vs_small_e8']),
                             interval(effects['large_e24_vs_small_e24']), interval(effects['data_by_budget_interaction'])])
    parts += [table(['Role', 'Panel', 'Metric', '1x data effect [95% CI]', '3x data effect [95% CI]', 'Data x budget [95% CI]'], rows),
              'The 242-panel Recall@100 interaction is +0.023697 [+0.007369,+0.040948]. '
              'The 191-panel step-coverage 3x data effect is +0.020101 '
              '[+0.007743,+0.034381]. Fresh MuSiQue 3x support recall improves +0.020255 '
              '[+0.001736,+0.045139]; fresh news 3x nDCG improves +0.027089 '
              '[+0.002411,+0.055295]. This pattern supports broader training coverage as '
              'one practical protection against repeated-exposure degradation. Absolute fresh '
              'MuSiQue recall at 3x still trails frozen; fresh news 3x ranking also trails '
              'frozen. These baselines are retained in the tables.',
              '![Paired data effects with all pointwise intervals](../plots/query_coverage_effects_20261130.svg)',
              '### Domain sensitivity',
              'Leaving one domain out recomputes the observed-domain point estimate. It is a '
              'descriptive concentration check, separate from the source/seed confidence intervals.']
    rows = []
    for panel in ('242', '191'):
        for metric in ('ndcg10', 'recall100', 'step100'):
            for contrast, label in (('large_e8_vs_small_e8', '1x'), ('large_e24_vs_small_e24', '3x')):
                r = audit['panels'][panel][metric][contrast]
                rows.append([panel, metric, label, f"{r['point']:+.6f}",
                             f"{r['positive_domains']}/{r['negative_domains']}/{r['unchanged_domains']}",
                             f"[{r['leave_one_domain_min']:+.6f},{r['leave_one_domain_max']:+.6f}]"])
    parts += [table(['Panel', 'Metric', 'Budget', 'Data effect', '+ / - / = domains', 'Leave-one-domain range'], rows),
              '## Final fusion: full candidate/scoring factorial',
              'Every deployed arm reranks exactly 100 documents with the same canonical task-tuned '
              'BGE checkpoint. Within-query population z scores are fused equally. CE uses '
              'the title query, 256-word / 256-token cap, 250-word document windows, '
              '192-word stride, pair length 510, FP16, max pooling, batch 32. The model SHA is '
              '`0227ff42dca10494dde631590b8a45fc659f1fa92e54a4aa25e87acacd24e682`.',
              'CE-only changes candidate membership; score-only fixes original membership and '
              'changes dense scores; candidate-only changes membership but retains original '
              'dense scoring; joint changes both. The two off-diagonal diagnostics need two '
              'query inputs, while joint deployment needs one. Shared score caching changes '
              'research compute, never the per-arm document budget.']
    for role, source in (('Development', fd), ('Fresh confirmation', ff)):
        rows = []
        for panel, block in source['panels'].items():
            s = block['scores']
            rows.append([panel, 'Frozen', f"{s['frozen_ce']['mean']:.6f}", '—', '—', f"{s['frozen']['mean']:.6f}"])
            for case in CASES:
                rows.append([panel, LABELS[case], *[f"{s[case+'__'+cell]['mean']:.6f}" for cell in ('ce', 'score_only', 'candidate_only', 'joint')]])
        parts += [f'### {role}', table(['Panel', 'Pool / updates', 'CE only', 'Scores only', 'Candidates only', 'Joint'], rows)]
    rows = []
    for panel, block in ff['panels'].items():
        for contrast in ('large_e8__joint_vs_small_e8__joint', 'large_e24__joint_vs_small_e24__joint', 'large_e8__joint_vs_frozen'):
            effect = block['effects'][contrast]
            rows.append([panel, contrast, interval(effect), ', '.join(f'{v:+.6f}' for v in effect['per_seed'])])
    parts += [table(['Fresh panel', 'Contrast', 'Mean [joint 95% CI]', 'Seed 431 / 432 / 433'], rows),
              'Fresh MuSiQue expanded-1x fusion is 0.585994 versus frozen 0.562699, '
              '+0.023295 [+0.005052,+0.042202]. Its isolated expansion effect relative to '
              'the paired 450-1x model is +0.003014; the remainder includes KL adaptation '
              'already present in the smaller-pool control. News expanded-1x is 0.807983 '
              'versus paired 0.803493 and frozen 0.795550. The 0.597695 MuSiQue 3x result '
              'is a secondary external setting, separate from the competition score and '
              'primary setting. All cases remain visible rather than selecting that peak.',
              '## Actual costs and inference budget',
              'No generative model is used in this comparison. Prompt/generation API calls '
              'are zero. Token counts below are actual encoder and CE input tokens, including '
              'repeated windows and padding where stated. A logical window input and a '
              'batched model forward are different cost units.']
    primary = cost['measured_uncached_deployed_arms']['large_e8_s431']
    combined = primary['combined']
    frozen = cost['measured_uncached_deployed_arms']['frozen']['combined']
    keys = [('Query inputs / question', 'query_model_inputs_per_query'),
            ('Query batch forwards / question (amortized)', 'query_forward_batches_per_query_amortized'),
            ('Query real input tokens / question', 'query_input_tokens_per_query'),
            ('Query padded tokens / question', 'query_padded_tokens_per_query'),
            ('CE documents / question', 'documents_per_query'),
            ('CE window inputs / question', 'window_model_inputs_per_query'),
            ('CE forward batches / question', 'forward_batches_per_query'),
            ('CE real input tokens / question', 'input_tokens_per_query'),
            ('CE padded tokens / question', 'padded_tokens_per_query'),
            ('CE scoring seconds / question', 'scoring_seconds_per_query'),
            ('Query + search + CE seconds / question', 'stage_sum_seconds_per_query'),
            ('Stage-sum throughput questions / second', 'stage_sum_queries_per_second'),
            ('CE job seconds / question incl. model load / preparation', 'ce_job_seconds_per_query_including_loading_preparation'),
            ('CE approximate process wall seconds / question', 'ce_approx_process_wall_seconds_per_query'),
            ('RTX3090 stage GPU-hours / 1,000 questions', 'rtx3090_compute_hours_per_1000'),
            ('RTX4060 search GPU-hours / 1,000 questions', 'rtx4060_search_hours_per_1000'),
            ('CE timed-job GPU-hours / 1,000 incl. load / preparation', 'ce_timed_job_gpu_hours_per_1000'),
            ('CE approximate full-process GPU-hours / 1,000', 'ce_approx_process_wall_gpu_hours_per_1000'),
            ('Query allocated tensor peak MiB', 'query_peak_allocated_mib'),
            ('CE allocated tensor peak MiB', 'ce_peak_allocated_mib'),
            ('CE CUDA reservation peak MiB', 'ce_peak_reserved_mib')]
    parts.append(table(['Measured 48:32 mixture', 'Frozen', '1,210 / 1x / seed 431'],
                       [[label, f'{frozen[key]:.6f}', f'{combined[key]:.6f}'] for label, key in keys]))
    rows = []
    for name, p in primary['by_dataset'].items():
        rows.append([name, p['queries'], f"{p['window_model_inputs_per_query']:.3f}",
                     f"{p['input_tokens_per_query']:.3f}", f"{p['padded_tokens_per_query']:.3f}",
                     f"{p['scoring_seconds_per_query']:.6f}", f"{p['scoring_seconds_p50']:.6f}",
                     f"{p['scoring_seconds_p95']:.6f}", f"{p['queries_per_second']:.6f}"])
    parts += [table(['Dataset', 'Q', 'CE windows/q', 'CE real tokens/q', 'CE padded tokens/q', 'CE s/q', 'p50 s', 'p95 s', 'q/s'], rows),
              'The reference mixture is 48:32, so 40% of questions use long news articles. '
              'Earlier 96:32 studies have a different mixture and shared-GPU load. These '
              'stage timings were taken on a shared server with separately loaded stages '
              'and different warm-up histories; they are deployment-budget measurements '
              'rather than a model-speedup or single-tenant latency claim. The approximate '
              'process timer includes imports/hashing/setup and has one-second file-mtime '
              'resolution. Query-encoder setup and job-wall audits are included in the JSON '
              'as separate stages, not silently omitted or combined into a supposed request latency.',
              'Tensor/reservation peaks exclude additional CUDA context and do not claim '
              'simultaneous encoder/CE residence. Frozen document indexes are reused. '
              'Runtime versions, full training/query profiles, every factorial arm\'s logical '
              'costs, and raw process-wall audit are retained in `query_coverage_cost_20261130.json`.',
              f"At the primary measured stage budget, 1,000 queries cost **{combined['rtx3090_compute_hours_per_1000']:.9f} × P3090 + "
              f"{combined['rtx4060_search_hours_per_1000']:.9f} × P4060**, where P is the actual hourly "
              'GPU rate in the user\'s currency. API charge is zero; a currency rate is not assumed. '
              'The full CE process is separately 1.016799 GPU-hours per 1,000 including startup; '
              'add separately measured encoder setup/search as appropriate to the deployment.',
              f"Training totals **{cost['training_seconds']:.6f} GPU-seconds** over eighteen "
              'full trajectories and 129,600 query inputs. The 1x snapshots are prefixes of '
              '3x trajectories and are counted once. Training tensor peaks are approximately '
              '818 MiB. Total process walltime and extra frozen-reference encoding are '
              'separately recorded for each seed.',
              f"New shared development CE work uses **{cost['development_additional_shared_ce_execution']['model_inputs']:,} windows**; "
              f"fresh union scoring uses **{cost['fresh_shared_ce_execution']['model_inputs']:,} windows** across two shards. "
              'Additional uncached cost-audit passes use 48,682 frozen and 48,480 primary '
              'windows. These are research costs, separate from one deployed arm. Fresh '
              'encoder research evaluates 1,200 query inputs (three seeds times five '
              'encodings of 80 questions), whereas primary deployment uses one per question.',
              '## Replays, prediction locks and retained evidence',
              'All 154,880 training vector entries match the fixed official corpus vectors; '
              'the original 450-row prefix, official positives and usable step masks match. '
              'All nine paired fold/seed sampler checks pass. Software replay reproduces '
              '1,664 archived fusion top-ten cases, plus synthetic metric/interaction checks.',
              'Frozen query encodings reproduce bitwise. The newly retrained 450/1x adapter '
              'weights are not bitwise equal to the older KL checkpoints, despite identical '
              'initialization and update/input/token/padding counters. Mean normalized-query '
              'cosine distances are 7.98e-7, 8.14e-7 and 7.91e-7. The paired data contrast '
              'uses the simultaneously retrained 450 control throughout. Parameter differences '
              'and checkpoint hashes remain archived without an untested attribution.',
              'Separate uncached CE timing has maximum logit differences of 0.013671875 '
              '(frozen) and 0.01171875 (primary) relative to shared scoring. Both reproduce '
              'the exact locked top-ten order and membership for all 80 questions. The '
              'locked primary predictions were never replaced with timing-pass predictions.',
              table(['Artifact', 'SHA256'], [[label, obj[key]] for label, obj, key in (
                  ('Development component ranks', dev, 'rank_sha256'),
                  ('Development fusion ranks', fd, 'rank_sha256'),
                  ('Fresh query manifest', fresh, 'query_sha256'),
                  ('Fresh component ranks', fresh, 'rank_sha256'),
                  ('Fresh CE rows', ff, 'ce_row_sha256'),
                  ('Fresh fusion ranks', ff, 'rank_sha256'))]),
              'Public pre-assessment history: protocol commit `069c56c`; passing gate and '
              'fresh selection `218d33b`; fresh component-prediction lock `000a5f9`; '
              'complete fresh fusion-prediction lock `8273c66`. All summary artifacts '
              'are registered separately from manuscript claims.',
              '## Contribution and next controlled question',
              'The research sequence now links three observed effects: adaptation can improve '
              'top-ten ranking while losing candidate evidence; protection objectives recover '
              'part of that loss but simple KL is a strong control; and the interaction '
              'between training coverage and repeated updates changes evidence retention. '
              'This round establishes the expanded official-data KL baseline that a new '
              'evidence-aware method should beat at the same update and inference budgets. '
              'Data expansion itself is a baseline improvement rather than a new architecture.',
              'The immediate next design should use this stronger baseline and explain a '
              'specific remaining error. A useful research question is whether controlling '
              'which evidence remains near the candidate boundary yields gains beyond full '
              'distribution KL across both short and long budgets. Future testing should '
              'retain random-cohort controls, a fresh independent collection, and the frozen '
              'official-dev policy. The current study ends with every planned case, cost '
              'measurement and confirmation result archived; it makes no new official-score '
              'or first-in-literature claim.',
              '## Per-seed component scores',
              'Each cell lists seeds 431 / 432 / 433. Complete Recall@1000, source-stratified '
              'effects and eligible-step denominators remain in the committed JSONs.']
    rows = []
    for role, source in (('dev', dev), ('fresh', fresh)):
        for panel, block in source['panels'].items():
            for case in CASES:
                rows.append([role, panel, LABELS[case],
                             ' / '.join(f'{v:.6f}' for v in block['scores']['ndcg10'][case]['per_seed']),
                             ' / '.join(f'{v:.6f}' for v in block['scores']['recall100'][case]['per_seed'])])
    parts.append(table(['Role', 'Panel', 'Pool / updates', 'nDCG@10 per seed', 'Recall@100 per seed'], rows))
    return '\n\n'.join(parts) + '\n'


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', type=Path, help='Optional private source root to archive the six public summary artifacts')
    cli.add_argument('--output', type=Path, default=ROOT/'docs/QUERY_DATA_COVERAGE_RESULTS_20261130.md')
    cli.add_argument('--plot-dir', type=Path, default=ROOT/'plots')
    args = cli.parse_args()
    directory = ROOT/'results/analysis'
    if args.experiment:
        for source, target in FILES.values():
            shutil.copyfile(args.experiment/source, directory/target)
    data = {key: read(directory/target) for key, (_, target) in FILES.items()}
    audit = robustness(data['development'])
    (directory/'query_coverage_robustness_20261130.json').write_text(json.dumps(audit, indent=2)+'\n', encoding='utf-8')
    figures(data, args.plot_dir)
    args.output.write_text(report(data, audit), encoding='utf-8')
    print(json.dumps({'report': str(args.output), 'figures': str(args.plot_dir),
                      'training_trajectories': data['cost']['new_training_trajectories'],
                      'confirmation_query_counts': {p: v['queries'] for p, v in data['confirmation']['panels'].items()}}, indent=2))


if __name__ == '__main__':
    main()
