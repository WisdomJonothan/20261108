# Manuscript and research-result versions

The maintained `docs/PAPER_4PAGE.md` and `paper/main.pdf` describe the frozen 0.3581 system and its fusion analysis. They remain a manuscript snapshot with that experimental scope. Later system research has a separately verified official-dev reference of 0.40674178096988606, recorded in the README and the evidence-consensus result artifacts.

The current working manuscript describes the 0.40674 configuration. The four-page ACL preprint rendering uses the current Markdown and its numbered references. Its evidence links point to the frozen `032e452` repository revision. The PDF is a December 2026 working draft with an author line reserved for the eventual manuscript. [Current PDF](../paper/system_revision_20261211.pdf) · [Markdown source](PAPER_SYSTEM_REVISION_20261211.md) · [Generated LaTeX](../paper/system_revision_20261211.tex)

Regenerate the working draft from the repository root with the existing ACL style and `pdflatex`.

```bash
python scripts/md2tex.py docs/PAPER_SYSTEM_REVISION_20261211.md paper/system_revision_20261211.tex \
  --working-draft \
  --source-url https://github.com/WisdomJonothan/20261108/blob/032e45237e7fa2b741b52bdd26b8d43963ea5db5/docs/PAPER_SYSTEM_REVISION_20261211.md
cd paper
pdflatex -halt-on-error -interaction=nonstopmode system_revision_20261211.tex
pdflatex -halt-on-error -interaction=nonstopmode system_revision_20261211.tex
```

The updated four-page manuscript describes the maintained system, fixed-budget candidate source selection and the passage-position intervention with matched batch shapes. Independent results include QASPER, MuSiQue, MultiHop-RAG, BRIGHT and a separate TIQ diagnostic for two evidence roles. The position and competition pipelines have measured cost records, and the figures used in the manuscript are checked against their artifacts. [Current working manuscript](PAPER_SYSTEM_REVISION_20261211.md)

The 2026-11-30 query-adaptation studies are first-stage retrieval experiments, accompanied by independent MuSiQue and temporal-news tables. Their scores belong to the corresponding diagnostic panels and corpora. They are documented in the new reports rather than inserted as a replacement official-system score in the older manuscript. The Chinese entry point is [the current research report](RESEARCH_STATUS_20261130.md).

The current contribution development connects fusion-objective alignment, evidence availability during query adaptation, matched protection targets, and a direction/radius intervention. The original reports, failed promotion gates, complete costs and source hashes remain retained for the next manuscript revision. `check_claims.py` verifies the registered artifact values and the claims explicitly marked as occurring in the manuscript; it does not mark all later research as already incorporated into that draft.

The subsequent [fixed-candidate fusion query comparison](FUSION_QUERY_CORRECTION_RESULTS_20261130.md)
adds eighteen new fits and a separate radius/official-training-data audit. Its
confirmation gate fails and its development/diagnostic results are retained
with that status. At that stage the programme totalled 72 new fits. The manuscript
snapshot, official-dev reference, newly assessed transfer tables and next
eligible training manifest retain separate scopes.

The following [official query-coverage comparison](QUERY_DATA_COVERAGE_RESULTS_20261130.md)
completes eighteen further trajectories and thirty-six budget checkpoints,
bringing the recent programme to 90 new fits. Its registered gate passes,
so a separately reserved 48 MuSiQue + 32 news block confirms the frozen
settings. Broader coverage improves evidence retention at matched budgets;
all final-fusion cases, secondary comparisons and actual uncached costs are
retained. These results are research artifacts for the next manuscript
revision. They add no official-dev/test score and leave both the original
paper snapshot and the maintained 0.40674178096988606 competition reference
with their original identities. The earlier study's failed gate is preserved;
the newly completed coverage study has its own protocol, model set and gate.

### Where the released official-dev score came from (December 3)

We replayed four archived runs on all 519 official dev queries with equal weight for each of the 13 domains. Each change in binary nDCG@10 has two terms. The membership term credits judged positives entering the top ten at their new positions and debits those leaving at their old positions. The second term measures position changes for judged positives present in both lists. The identity holds separately on every query.

| Change in released system | Before | After | Net membership | Position of retained positives | Total change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense to zero-shot CE fusion | .29428 | .32491 | +.01200 | +.01863 | +.03063 |
| Zero-shot to paper fine-tuned fusion | .32491 | .35810 | +.01606 | +.01713 | +.03319 |
| Paper fusion to maintained system | .35810 | .40674 | +.03167 | +.01697 | +.04864 |

The maintained system gained in all 13 domain means. At the query level 213 scores rose, 165 tied and 141 fell. Newly admitted positives contributed +.04782 and departing positives cost .01615. Thus changes in top-ten membership accounted for 65.1% of the observed gain. The domain-macro head contained an additional 0.152 judged positives per query. Omitting any single domain gave gains from .04364 to .05213. A paired bootstrap grouping queries by shared positive documents or query family within domain gave a 95% interval of [.03001, .06839]. Development repeatedly used these data. The interval describes variation across the evaluated queries and leaves development selection effects unquantified.

This comparison accounts for where score was earned, across the full difference between two systems. Testing which individual intervention earned it requires matched ablations. The [analysis script](../scripts/compare_released_dev_systems.py) and [per-query accounting and run hashes](../results/analysis/released_dev_score_attribution_20261203.json.gz) reproduce both decompositions, including a second decomposition by ideal ordering at fixed positive count.

### How often the official dev topics occur in the released runs

We counted saved predictions at Git revision `5febbba` without opening relevance judgments or scoring a policy. Of 800 tracked TREC files under `runs/`, 683 contain exclusively official dev query IDs. Fifty naming families cover all 519 topics and all 13 domains with ten distinct documents per topic. Collapsing byte-independent families with identical ranked documents leaves **49 distinct complete rankings**. The remaining 117 files contain other or mixed query inventories. JSON experiments, notebook runs and unarchived evaluations fall outside this count.

Across complete families the median dev question received **45 different top-ten orders** (range 29–49). Including partial-domain families gives a median of 47 orders and 32 different top-ten document sets per question. This quantifies the breadth of historical prediction reuse; the number of times humans inspected a metric and the size of selection optimism are separate quantities. We report 0.40674 as a development-set result. New method selection uses source-disjoint TRAIN folds, independent corpora carry their own score tables, and the organizer's future hidden test supplies the competition result. [Full inventory and run-level Git blob IDs](../results/analysis/official_dev_prediction_inventory_20261203.json.gz) · [Label-free inventory script](../scripts/inventory_official_dev_predictions.py)

### Candidate scope across training, evaluation and transfer (December 5)

The cleanest analysis contrast now holds the query, relevance judgments and model fixed while changing the set of competing documents. On native TRAIN, a query adaptation that scored .24509 within the old top hundred scored .18961 over the domain corpus. Adding and weighting outside competitors recovered native effectiveness. Training relative to the current hundredth competing score yielded .25988 nDCG@10 versus .23489 for the frozen encoder on whole-domain holdouts. Its Recall@100 gain was .00507, so the observed effect primarily concerns the head. On QASPER the same dynamic boundary improved paragraph retrieval by .01169 inside the provided paper. Extending the same questions to the full 416-paper text collection reduced this gain by .01529, with an interval [−.02298, −.00723] across papers. The native and independent findings support analyzing candidate scope whenever a ranking effect is transferred to deployment. This result is reported alongside the established system development scores. [Native and independent candidate-scope contrasts](COMPETITIVE_RETRIEVAL_MARGIN_20261205.md)

Two additional native seeds replicate the direction of the fixed-candidate BGE gain at smaller magnitudes. The three-seed mean is +.00670 [−.00995, +.01997], versus +.01432 for the original seed. Report it as an optimization sensitivity result. The independent QASPER size-matched test adds 512 paragraphs per question with two query-independent sampling policies. The dynamic-minus-frozen gain is .00611 larger under topical selection [.00118, .01120], while source evidence retrieval declines for both models. The common stem across the studies is sensitivity to the search competition, with measured limits on transfer to the final ranking. [Native seed replication](COMPETITIVE_RETRIEVAL_MARGIN_20261205.md) · [Independent candidate-size controls](QASPER_CANDIDATE_GROWTH_20261205.md)
