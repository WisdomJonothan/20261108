# Read deep challengers on the frozen slot-30 topics

The light preview's most favorable topic mask still leaves +.01370 ideal gain if the right candidate can be found. Hold that exact mask and its 126 edits fixed on the complete 1,211-question TRAIN roster. Keep the original first 29 documents and incumbent at raw rank 30. For each edited question, score all 200 candidates from raw mxbai positions 101–300 and the incumbent. Reuse this project's pinned Yuanbao checkpoint in BF16, full question, original dispersed excerpt policy, temporal relevance instruction, and length-aware inference. Archive only model opinions, document identities and input fingerprints. The inference corpus remains the organizer's existing data.

Compare the original lexical pointwise nomination on those same 126 questions with semantic nomination from the first 50 deep candidates, and full semantic nomination from all 200. Choose the largest pretrained logit, breaking ties by archived original order. Each evaluation keeps 30 candidates and modifies the same one slot. The 50-candidate comparison reuses the shared physical 200-candidate measurement. Report both logical screening costs and the unique physical cost. Compute the ideal nDCG@10 of each chosen 30 using the full judgments, relevant admissions, and the unchanged relevant losses. Keep the rank-30 incumbent score for diagnosis. Freeze the original and new choices before grading. Do not train, tune, or grade against official dev or test, or blend any independent data into the run.

Proceed to matched 30-document end-to-end reranking if semantic200 improves the ideal candidate score by at least +.004 against the lexical nomination under the same question mask, with a positive shared-support lower bound and positive gain against the unchanged pool. The existing .01370 label-guided headroom is a diagnostic ceiling, and the result of this stage concerns candidate availability. BGE and the maintained evidence reader require their own evaluation after this screen. [Matched topic versus nomination audit](DEEP_CUTOFF_EXCHANGE_20261212.md)

Freeze one secondary comparison before seeing any neural results. Refit the original lexical pointwise scorer on the original complementary TRAIN folds, require its first choice to reproduce, and retain its 50 highest-scoring deep candidates for each of the same 126 questions. The semantic reader nominates one of those 50 using the already scheduled 200-document score bank. Compare against semantic selection from the first 50 deep candidates in mxbai order. The two arms have the same number of semantic inputs and the same final candidate count. Record each arm's exact input-token count and the extra CPU time for lexical selection. The primary promotion criterion stays as specified above.

## Evidence-step opportunity in the original shortlist

Official TRAIN has step judgments for **1,121** of the 1,211 questions, covering **2,762** steps. In **168** annotated questions, ranks 101–300 contain a document supporting a step absent from raw mxbai's first 30. A label-guided policy that may replace rank 30 once or keep it would add at most **216** net steps on this full annotated panel. Among the **114** annotated questions with a frozen edit, 20 have any such opportunity and a best-case swap can add **26** steps. The original lexical pointwise and context-dependent nominations each recover **one** step and lose none on this same mask.

These counts measure access to step evidence within thirty candidates. The document relevance score and actual evidence entering the final ten are measured separately. The available step supervision tells us which documents support each step. A judgment of whether a specific date actually belongs to the requested event requires inspecting that event and its associated text. [Per-query step audit](../results/analysis/deep_cutoff_lexical_steps_20261213.json.gz) · [Grounded annotation audit](GROUNDED_TIME_PAIRS_PREPARATION_20261202.md)

```bash
python scripts/audit_deep_cutoff_steps.py --data "$DATA_ROOT" \
    --predictions results/analysis/deep_cutoff_exchange_predictions_20261212.json.gz \
    --output "$WORK/lexical-steps.json.gz"
```
